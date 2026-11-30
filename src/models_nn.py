"""Causal temporal architecture/seed ensemble and legacy bundle-compatible NN.

Every input sequence ends at the prediction date and remains inside one repair
cycle. Auxiliary future labels are constructed only inside the training fold,
with observation masks for unknown dates and incomplete failure episodes.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

from src.causal import past_history_mask, repair_cycle_ids
from src.schema import COLUMN_ALIASES, ResolvedSchema

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def build_causal_sequences(
    df: pd.DataFrame,
    X_features: pd.DataFrame,
    seq_cols: list[str],
    schema: ResolvedSchema,
    seq_len: int = 21,
    history_df: pd.DataFrame | None = None,
    history_X: pd.DataFrame | None = None,
    scaler_mean: np.ndarray | None = None,
    scaler_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal sequences in input order; omitted scalers fit training data only.

    Validation/test calls must pass both scalers returned by the training call.
    History-bearing calls cannot fit scalers, because targets may be future rows.
    """
    if (scaler_mean is None) != (scaler_std is None):
        raise ValueError("Provide both training scaler_mean and scaler_std")
    if (history_df is not None or history_X is not None) and scaler_mean is None:
        raise ValueError("Inference with history requires fitted training scalers")
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    aid_col = schema.col("asset_id")
    date_col = schema.col("date")
    dsr_col = schema.col("days_since_repair")

    use_hist = history_df is not None and history_X is not None and len(history_df) > 0
    if use_hist:
        h_mask = past_history_mask(df, history_df, aid_col, date_col)
        h_df = history_df.iloc[h_mask].copy()
        h_X = history_X.iloc[h_mask].reindex(columns=seq_cols)
        h_df["__is_target__"] = False
        h_df["__orig_pos__"] = -1

        t_df = df.copy()
        t_df["__is_target__"] = True
        t_df["__orig_pos__"] = np.arange(len(t_df))
        t_X = X_features.reindex(columns=seq_cols)

        metadata_cols = [c for c in [aid_col, date_col, dsr_col, "__is_target__", "__orig_pos__"] if c and (c in t_df.columns or c in h_df.columns)]
        meta = pd.concat([h_df.reindex(columns=metadata_cols), t_df.reindex(columns=metadata_cols)], ignore_index=True)
        feat_mat = pd.concat([h_X, t_X], ignore_index=True).to_numpy(dtype=np.float32)
    else:
        meta = df[[c for c in [aid_col, date_col, dsr_col] if c and c in df.columns]].copy().reset_index(drop=True)
        meta["__is_target__"] = True
        meta["__orig_pos__"] = np.arange(len(meta))
        feat_mat = X_features.reindex(columns=seq_cols).to_numpy(dtype=np.float32)

    # Standardize strictly using train statistics
    if scaler_mean is None or scaler_std is None:
        finite = np.isfinite(feat_mat)
        counts = finite.sum(axis=0)
        totals = np.where(finite, feat_mat, 0.0).sum(axis=0, dtype=np.float64)
        scaler_mean = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
        centered = np.where(finite, feat_mat - scaler_mean[None, :], 0.0)
        squared_totals = np.square(centered).sum(axis=0, dtype=np.float64)
        variance = np.divide(squared_totals, counts, out=np.zeros_like(totals), where=counts > 0)
        scaler_std = np.sqrt(variance)
        scaler_mean = np.where(np.isfinite(scaler_mean), scaler_mean, 0.0).astype(np.float32)
        scaler_std = np.where(np.isfinite(scaler_std) & (scaler_std > 1e-6), scaler_std, 1.0).astype(np.float32)

    feat_mat = (feat_mat - scaler_mean[None, :]) / scaler_std[None, :]
    feat_mat = np.nan_to_num(feat_mat, nan=0.0, posinf=0.0, neginf=0.0)
    feat_mat = np.clip(feat_mat, -8.0, 8.0)

    # Sort by (asset_id, date) to build causal windows inside each repair cycle
    meta["__dt__"] = pd.to_datetime(meta[date_col])
    meta["__row__"] = np.arange(len(meta))
    meta = meta.sort_values([aid_col, "__dt__", "__row__"]).reset_index(drop=True)
    feat_sorted = feat_mat[meta["__row__"].to_numpy()]

    cycle_id = repair_cycle_ids(meta, aid_col, date_col, dsr_col)
    keys = meta[aid_col].astype(str) + "__c" + cycle_id.astype(str)

    key_arr = keys.to_numpy()
    is_target = meta["__is_target__"].to_numpy(dtype=bool)
    orig_pos = meta["__orig_pos__"].to_numpy(dtype=int)

    n_target = int(is_target.sum())
    n_feat = feat_sorted.shape[1]
    # Add 1 channel for valid-step mask so the network knows real history length (cold-start aware!)
    seqs = np.zeros((n_target, seq_len, n_feat + 1), dtype=np.float32)

    change_idx = np.flatnonzero(key_arr[1:] != key_arr[:-1]) + 1
    bounds = np.concatenate([[0], change_idx, [len(meta)]])

    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        for t in range(b0, b1):
            if not is_target[t]:
                continue
            pos = orig_pos[t]
            w_start = max(b0, t - seq_len + 1)
            length = t - w_start + 1
            seqs[pos, seq_len - length :, :n_feat] = feat_sorted[w_start : t + 1]
            seqs[pos, seq_len - length :, n_feat] = 1.0

    return seqs, scaler_mean, scaler_std


def build_fold_auxiliary_targets(
    train_df: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
    *,
    extra_horizons: tuple[int, ...] = (),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Derive auxiliary labels exclusively from the supplied training partition.

    Horizons contain the current day and the following h-1 calendar days, matching
    the supplied seven-day labels. A fault date is confirmed only by an observed
    next-day healthy transition. Terminal positive runs and gaps
    never become synthetic failure dates. Exact-time labels stay within an
    observed, uninterrupted repair cycle. The given 7d label also proves healthy
    3d negatives and positive 14d labels without revealing an exact failure date.
    """
    n = len(train_df)
    labels = np.asarray(y_train_str, dtype=object)
    if len(labels) != n:
        raise ValueError("Training labels must align with training rows")
    horizons = tuple(dict.fromkeys((3, 14, *extra_horizons)))
    if any(not isinstance(h, int) or h < 1 or h == 7 for h in extra_horizons):
        raise ValueError('Extra horizons must be positive integers distinct from 7')
    names = ("fault_7d", "log_days_to_fault", *(f"fault_{h}d" for h in horizons))
    targets = {name: np.zeros(n, dtype=np.float32) for name in names}
    masks = {name: np.zeros(n, dtype=bool) for name in names}
    known = pd.notna(labels)
    positive = known & (labels != schema.healthy_label)
    targets["fault_7d"][:] = positive.astype(np.float32)
    masks["fault_7d"][:] = known
    for h in horizons:
        name = f'fault_{h}d'
        if h < 7:
            masks[name][:] = known & ~positive
        else:
            targets[name][positive] = 1.0
            masks[name][positive] = True
    if n == 0:
        return targets, masks
    age_col = schema.col("days_since_repair")
    work = pd.DataFrame({
        "asset": train_df[schema.col("asset_id")].astype(str).to_numpy(),
        "date": pd.to_datetime(train_df[schema.col("date")]).to_numpy(dtype="datetime64[D]"),
        "age": pd.to_numeric(train_df[age_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if age_col and age_col in train_df else np.full(n, np.nan),
        "positive": positive, "known": known, "position": np.arange(n),
    }).sort_values(["asset", "date", "position"])
    work["cycle"] = repair_cycle_ids(work, "asset", "date", "age")
    for _, asset in work.groupby("asset", sort=False):
        day = asset["date"].to_numpy(dtype="datetime64[D]")
        cycles = asset["cycle"].to_numpy()
        pos = asset["positive"].to_numpy()
        labeled = asset["known"].to_numpy()
        original = asset["position"].to_numpy()
        # Gaps, invalid dates/labels, and repairs delimit exact-date evidence.
        daily = np.diff(day).astype("timedelta64[D]").astype(np.int64) == 1
        reset = cycles[1:] != cycles[:-1]
        cuts = np.flatnonzero(~daily | reset | ~labeled[:-1] | ~labeled[1:]) + 1
        bounds = np.r_[0, cuts, len(asset)]
        for left, right in zip(bounds[:-1], bounds[1:]):
            if np.isnat(day[left]) or not labeled[left]:
                continue
            events: list[np.datetime64] = []
            unresolved: list[np.datetime64] = []
            i = left
            while i < right:
                if not pos[i]:
                    i += 1
                    continue
                start = i
                while i + 1 < right and pos[i + 1]:
                    i += 1
                # The next row may begin a new repair cycle but must be in train.
                next_i = i + 1
                observed_next_day = next_i < len(day) and daily[i] and labeled[next_i]
                # A repair may be preventive while the same future fault remains
                # inside the 7d horizon; only a healthy transition dates its end.
                confirmed = observed_next_day and not pos[next_i]
                if confirmed:
                    events.append(day[i])
                else:
                    unresolved.append(day[start])
                i += 1
            events_arr = np.asarray(events, dtype="datetime64[D]")
            for i in range(left, right):
                row = original[i]
                future_events = events_arr[events_arr >= day[i]]
                if len(future_events):
                    delta = int((future_events[0] - day[i]) / np.timedelta64(1, "D"))
                    targets["log_days_to_fault"][row] = np.log1p(delta)
                    masks["log_days_to_fault"][row] = True
                    for horizon in horizons:
                        name = f"fault_{horizon}d"
                        targets[name][row] = float(delta < horizon)
                        masks[name][row] = True
                for horizon in horizons:
                    name = f'fault_{horizon}d'
                    horizon_end = day[i] + np.timedelta64(horizon - 1, "D")
                    # Inferred negatives require complete calendar follow-up.
                    if not masks[name][row] and horizon_end <= day[right - 1]:
                        if not any(start <= horizon_end for start in unresolved):
                            masks[name][row] = True
    return targets, masks


def augment_cold_start(x: Any, rng: np.random.Generator, probability: float = 0.25) -> Any:
    """Randomly left-truncate real history while preserving the current endpoint."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Cold-start probability must lie in [0, 1]")
    if x.shape[1] <= 1 or probability == 0:
        return x
    augmented = x.clone()
    for row in np.flatnonzero(rng.random(len(x)) < probability):
        valid_positions = torch.nonzero(x[row, :, -1] > 0, as_tuple=False).flatten()
        if len(valid_positions) > 1:
            # At least one real old step is removed; the last real step survives.
            keep = int(rng.integers(1, len(valid_positions)))
            cutoff = int(valid_positions[-keep].item())
            augmented[row, :cutoff] = 0.0
    return augmented


def _amp_context(device: Any, enabled: bool = True) -> Any:
    use_bf16 = enabled and device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()


if TORCH_AVAILABLE:

    class CausalTemporalDualNet(nn.Module):
        def __init__(self, in_dim: int, n_fault_classes: int, hidden_dim: int = 96, dropout: float = 0.25):
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            # Causal 1D convolutions (left-padding only so kernel never sees future!)
            self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=0)
            self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, padding=0)
            self.norm_c = nn.LayerNorm(hidden_dim)
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                dropout=dropout,
                bidirectional=False,  # STRICTLY causal unidirectional GRU
            )
            self.drop = nn.Dropout(dropout)
            self.risk_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            self.fault_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_fault_classes),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # x: (B, L, F)
            h = self.in_proj(x)
            # Causal left-padded convs
            hc = h.transpose(1, 2)  # (B, H, L)
            c1 = torch.nn.functional.pad(hc, (2, 0))
            c1 = torch.nn.functional.gelu(self.conv1(c1))
            c2 = torch.nn.functional.pad(c1, (4, 0))
            c2 = torch.nn.functional.gelu(self.conv2(c2))
            h_conv = self.norm_c((hc + c2).transpose(1, 2))

            gru_out, _ = self.gru(h_conv)
            last_h = gru_out[:, -1, :]
            # Recency-weighted mean over last 5 days
            recent_h = gru_out[:, -5:, :].mean(dim=1)
            rep = self.drop(torch.cat([last_h, recent_h], dim=-1))

            risk_logit = self.risk_head(rep).squeeze(-1)
            fault_logits = self.fault_head(rep)
            return risk_logit, fault_logits


    def causal_attention_mask(length: int, window: int | None = None, device: Any = None) -> torch.Tensor:
        """Boolean attention exclusion mask: future keys and keys outside the window."""
        position = torch.arange(length, device=device)
        age = position[:, None] - position[None, :]
        return (age < 0) | (age >= window) if window is not None else age < 0


    class _CausalConvBlock(nn.Module):
        def __init__(self, hidden_dim: int, kernel_size: int, dilation: int, dropout: float):
            super().__init__()
            self.left_pad = (kernel_size - 1) * dilation
            self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, dilation=dilation)
            # LayerNorm operates independently per day, unlike temporal BatchNorm.
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(torch.nn.functional.pad(x.transpose(1, 2), (self.left_pad, 0)))
            return self.norm(x + self.dropout(torch.nn.functional.gelu(h.transpose(1, 2))))


    class _TemporalTaskNet(nn.Module):
        def __init__(self, in_dim: int, n_fault_classes: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.attention_score = nn.Linear(hidden_dim, 1)
            self.readout = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
            self.risk_head = nn.Linear(hidden_dim, 1)
            self.fault_head = nn.Linear(hidden_dim, n_fault_classes)
            self.auxiliary_head = nn.Linear(hidden_dim, 3)

        def _project(self, x: torch.Tensor) -> torch.Tensor:
            return self.in_proj(x) * (x[:, :, -1:] > 0).to(x.dtype)

        def forward(self, x: torch.Tensor, return_aux: bool = False) -> Any:
            h = self.encode_steps(x)
            valid = x[:, :, -1] > 0
            scores = self.attention_score(h).squeeze(-1).float()
            # Stable even for a deliberately all-zero input sequence.
            weights = torch.softmax(scores.masked_fill(~valid, -1e4), dim=1) * valid
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            pooled = (h * weights.unsqueeze(-1).to(h.dtype)).sum(dim=1)
            rep = self.readout(torch.cat([h[:, -1], pooled], dim=-1))
            risk = self.risk_head(rep).squeeze(-1)
            fault = self.fault_head(rep)
            if not return_aux:
                return risk, fault
            aux = self.auxiliary_head(rep)
            return risk, fault, {
                "fault_3d": aux[:, 0], "fault_7d": risk,
                "fault_14d": aux[:, 1], "log_days_to_fault": aux[:, 2],
            }


    class TCNGRUAttentionNet(_TemporalTaskNet):
        """Dilated causal TCN, unidirectional GRU and masked attention pooling."""
        def __init__(self, in_dim: int, n_fault_classes: int, hidden_dim: int = 96, dropout: float = 0.25):
            super().__init__(in_dim, n_fault_classes, hidden_dim, dropout)
            self.tcn = nn.Sequential(*[_CausalConvBlock(hidden_dim, 3, d, dropout) for d in (1, 2, 4)])
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)

        def encode_steps(self, x: torch.Tensor) -> torch.Tensor:
            h, _ = self.gru(self.tcn(self._project(x)))
            return h


    class CausalTransformerNet(_TemporalTaskNet):
        """Sinusoidal position encoding and a 35-position causal attention mask."""
        def __init__(self, in_dim: int, n_fault_classes: int, hidden_dim: int = 96, dropout: float = 0.25):
            super().__init__(in_dim, n_fault_classes, hidden_dim, dropout)
            heads = next(h for h in (4, 2, 1) if hidden_dim % h == 0)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 3,
                dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
            )
            # Disable nested-tensor/fast-path shortcuts so the explicit band mask
            # is retained identically for training, eval and CPU/GPU inference.
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(hidden_dim)

        def encode_steps(self, x: torch.Tensor) -> torch.Tensor:
            h = self._project(x)
            length, dim = h.shape[1:]
            position = torch.arange(length, device=h.device, dtype=torch.float32).unsqueeze(1)
            frequency = torch.exp(torch.arange(0, dim, 2, device=h.device, dtype=torch.float32) * (-math.log(10000.0) / dim))
            pe = torch.zeros(length, dim, device=h.device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(position * frequency)
            pe[:, 1::2] = torch.cos(position * frequency[: dim // 2])
            h = h + pe.to(h.dtype).unsqueeze(0)
            mask = causal_attention_mask(length, window=35, device=h.device)
            # Padded tokens are excluded as keys. A padded query retains its own
            # diagonal so an entirely padded prefix never produces NaN attention.
            valid = x[:, :, -1] > 0
            row_mask = mask.unsqueeze(0) | ~valid.unsqueeze(1)
            diagonal = torch.eye(length, dtype=torch.bool, device=h.device).unsqueeze(0)
            row_mask = row_mask & ~(diagonal & ~valid.unsqueeze(-1))
            heads = self.encoder.layers[0].self_attn.num_heads
            h = self.encoder(h, mask=row_mask.repeat_interleave(heads, dim=0))
            return self.final_norm(h) * valid.unsqueeze(-1)


    class MultiScaleResNet(_TemporalTaskNet):
        """Parallel left-padded residual convolutions at several temporal scales."""
        def __init__(self, in_dim: int, n_fault_classes: int, hidden_dim: int = 96, dropout: float = 0.25):
            super().__init__(in_dim, n_fault_classes, hidden_dim, dropout)
            self.branches = nn.ModuleList([
                nn.Sequential(*[_CausalConvBlock(hidden_dim, k, d, dropout) for d in (1, 2, 4)])
                for k in (3, 5, 7)
            ])
            self.merge = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))

        def encode_steps(self, x: torch.Tensor) -> torch.Tensor:
            h = self._project(x)
            return h + self.merge(torch.cat([branch(h) for branch in self.branches], dim=-1))


def create_temporal_model(
    architecture: str, in_dim: int, n_fault_classes: int,
    hidden_dim: int = 96, dropout: float = 0.25,
) -> Any:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed.")
    models = {
        "legacy": CausalTemporalDualNet, "tcn_gru_attention": TCNGRUAttentionNet,
        "transformer": CausalTransformerNet, "multiscale_resnet": MultiScaleResNet,
    }
    if architecture not in models:
        raise ValueError(f"Unknown temporal NN architecture: {architecture}")
    return models[architecture](in_dim, n_fault_classes, hidden_dim, dropout)


@dataclass
class TemporalNNWrapper:
    seq_cols: list[str]
    seq_len: int
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    fault_classes: list[str]
    state_dict: dict[str, Any]
    in_dim: int
    hidden_dim: int = 96
    architecture: str = "legacy"
    dropout: float = 0.25
    amp: bool = True
    training_metadata: dict[str, Any] = field(default_factory=dict)

    def predict(
        self,
        df: pd.DataFrame,
        X_features: pd.DataFrame,
        schema: ResolvedSchema,
        history_df: pd.DataFrame | None = None,
        history_X: pd.DataFrame | None = None,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if len(df) == 0:
            return np.empty(0, dtype=np.float32), np.empty((0, len(self.fault_classes)), dtype=np.float32)
        if batch_size < 1:
            raise ValueError("Prediction batch_size must be positive")
        model = create_temporal_model(
            getattr(self, "architecture", "legacy"), self.in_dim, len(self.fault_classes), self.hidden_dim,
            getattr(self, "dropout", 0.25),
        ).to(device)
        model.load_state_dict(self.state_dict)
        model.eval()

        seqs, _, _ = build_causal_sequences(
            df,
            X_features,
            self.seq_cols,
            schema,
            seq_len=self.seq_len,
            history_df=history_df,
            history_X=history_X,
            scaler_mean=self.scaler_mean,
            scaler_std=self.scaler_std,
        )
        risks = []
        faults = []
        with torch.no_grad():
            for i in range(0, len(seqs), batch_size):
                bx = torch.from_numpy(seqs[i : i + batch_size]).to(device)
                with _amp_context(device, getattr(self, "amp", True)):
                    r_log, f_log = model(bx)
                risks.append(torch.sigmoid(r_log.float()).cpu().numpy())
                faults.append(torch.softmax(f_log.float(), dim=-1).cpu().numpy())
        return np.concatenate(risks, axis=0), np.concatenate(faults, axis=0)


@dataclass
class TemporalNNEnsemble:
    """Serializable architecture/seed bag with the historical dual-output API."""
    members: list[TemporalNNWrapper]

    @property
    def fault_classes(self) -> list[str]:
        return self.members[0].fault_classes

    def predict_by_family(
        self, df: pd.DataFrame, X_features: pd.DataFrame, schema: ResolvedSchema,
        history_df: pd.DataFrame | None = None, history_X: pd.DataFrame | None = None,
        batch_size: int = 512,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for member in self.members:
            prediction = member.predict(df, X_features, schema, history_df, history_X, batch_size)
            grouped.setdefault(member.architecture, []).append(prediction)
        return {
            name: (np.mean([r for r, _ in predictions], axis=0), np.mean([f for _, f in predictions], axis=0))
            for name, predictions in grouped.items()
        }

    def predict(
        self, df: pd.DataFrame, X_features: pd.DataFrame, schema: ResolvedSchema,
        history_df: pd.DataFrame | None = None, history_X: pd.DataFrame | None = None,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        predictions = list(self.predict_by_family(df, X_features, schema, history_df, history_X, batch_size).values())
        if not predictions:
            raise ValueError("Temporal NN ensemble has no fitted members")
        return np.mean([r for r, _ in predictions], axis=0), np.mean([f for _, f in predictions], axis=0)


def select_sequence_columns(X: pd.DataFrame, schema: ResolvedSchema | None = None) -> list[str]:
    """Select compact, high-signal per-day features for the temporal sequence network."""
    excluded_roles = ("asset_id", "row_id", "target", "workshop")
    excluded_columns = {alias for role in excluded_roles for alias in COLUMN_ALIASES[role]}
    if schema is not None:
        excluded_columns.update(schema.col(role).lower() for role in excluded_roles if schema.col(role))

    def is_identifier(column: str) -> bool:
        source = column.lower()
        prefixes = ("raw__", "res__", "z__", "exp__", "raw_", "res_", "z_", "exp_")
        while prefix := next((prefix for prefix in prefixes if source.startswith(prefix)), None):
            source = source[len(prefix):]
        source = source.split("__", 1)[0]
        while source.endswith("_ffill"):
            source = source.removesuffix("_ffill")
        return source in excluded_columns

    candidates = [column for column in X.columns if not is_identifier(column)]
    selected = []
    for c in candidates:
        if (
            c.startswith("z__")
            or c.startswith("res__")
            or c.startswith("phys__")
            or c.startswith("global__")
            or c.startswith("is_type_")
            or c.startswith(("peer_z__", "v7__", "v8_"))
            or c in ("days_since_repair", "log_days_since_repair", "just_repaired_3d", "raw__load_pct", "raw__ambient_temp", "doy_sin", "doy_cos")
        ):
            selected.append(c)
    return selected if selected else [column for column in candidates if pd.api.types.is_numeric_dtype(X[column])][:64]


def fit_temporal_nn_fold(
    train_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train_str: np.ndarray,
    val_df: pd.DataFrame | None,
    X_val: pd.DataFrame | None,
    y_val_str: np.ndarray | None,
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    seed: int = 42,
) -> TemporalNNEnsemble | None:
    """Fit fixed-epoch fold models using training rows and labels only.

    Validation arguments are retained for callers and old integrations. Neither
    validation features nor labels participate in fitting or model selection.
    """
    if not TORCH_AVAILABLE or not cfg.get("models", {}).get("use_temporal_nn", True):
        return None

    m_cfg = cfg.get("models", {})
    architectures = m_cfg.get("nn_architectures", ["tcn_gru_attention"])
    if isinstance(architectures, str):
        architectures = [architectures]
    allowed = {"tcn_gru_attention", "transformer", "multiscale_resnet"}
    if not architectures or any(name not in allowed for name in architectures):
        raise ValueError(f"nn_architectures must contain supported families: {sorted(allowed)}")
    architectures = list(dict.fromkeys(architectures))
    seeds = m_cfg.get("nn_seeds", [seed])
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("nn_seeds must be a nonempty integer seed list")
    if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in seeds):
        raise ValueError("nn_seeds must contain integer seeds")
    seeds = list(dict.fromkeys(int(s) for s in seeds))
    seq_len = int(m_cfg.get("nn_seq_len", 21))
    epochs = int(m_cfg.get("nn_epochs", 14))
    batch_size = int(m_cfg.get("nn_batch_size", 256))
    lr = float(m_cfg.get("nn_lr", 0.0015))
    hidden_dim = int(m_cfg.get("nn_hidden_dim", 96))
    dropout = float(m_cfg.get("nn_dropout", 0.25))
    augmentation_probability = float(m_cfg.get("nn_cold_start_prob", 0.25))
    use_amp = bool(m_cfg.get("nn_amp", True))
    use_swa = bool(m_cfg.get("nn_swa", True))
    multi_horizon = bool(m_cfg.get("nn_multi_horizon", True))
    v9_joint_loss = bool(m_cfg.get('nn_v9_joint_loss', False))
    if epochs < 1 or batch_size < 1 or hidden_dim < 1 or lr <= 0:
        raise ValueError("NN epochs, batch size, hidden dimension and learning rate must be positive")
    if not 0 <= augmentation_probability <= 1:
        raise ValueError("nn_cold_start_prob must lie in [0, 1]")
    if len(train_df) == 0 or not schema.fault_classes:
        raise ValueError("Temporal NN requires training rows and fault classes")

    seq_cols = select_sequence_columns(X_train, schema)
    preferred = m_cfg.get('nn_feature_columns')
    if preferred:
        accepted = set(seq_cols)
        seq_cols = [column for column in preferred if column in accepted]
        if not seq_cols:
            raise ValueError('NN feature selection removed every permitted column')
    fault_classes = schema.fault_classes
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}

    X_seq_tr, mean_, std_ = build_causal_sequences(train_df, X_train, seq_cols, schema, seq_len=seq_len)
    y_train_str = np.asarray(y_train_str, dtype=object)
    y_bin_tr = (y_train_str != schema.healthy_label).astype(np.float32)
    auxiliary, auxiliary_masks = build_fold_auxiliary_targets(train_df, y_train_str, schema)
    y_cls_tr = np.array([fault_to_idx.get(c, -100) for c in y_train_str], dtype=np.int64)
    aux_names = ("fault_3d", "fault_14d", "log_days_to_fault")
    aux_values = np.stack([auxiliary[name] for name in aux_names], axis=1)
    aux_mask_values = np.stack([auxiliary_masks[name] for name in aux_names], axis=1)
    if v9_joint_loss:
        from src.models_gbdt import build_smooth_proximity_target
        proximity, _ = build_smooth_proximity_target(train_df, y_train_str, schema)
        aux_values = np.column_stack([aux_values, proximity]).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = X_seq_tr.shape[2]

    pos_cnt = max(1.0, float(y_bin_tr.sum()))
    neg_cnt = max(1.0, float(len(y_bin_tr) - pos_cnt))
    pos_weight = torch.tensor([min(12.0, float(np.sqrt(neg_cnt / pos_cnt)))], device=device)

    # Balanced class weights for fault classification head
    cls_counts = np.bincount(y_cls_tr[y_cls_tr >= 0], minlength=len(fault_classes)).astype(np.float32)
    cls_w = np.where(cls_counts > 0, cls_counts.sum() / (len(fault_classes) * np.maximum(cls_counts, 1.0)), 1.0)
    cls_w = np.clip(cls_w, 0.2, 8.0)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=device), ignore_index=-100, label_smoothing=0.04)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ds = TensorDataset(
        torch.from_numpy(X_seq_tr),
        torch.from_numpy(y_bin_tr),
        torch.from_numpy(y_cls_tr),
        torch.from_numpy(aux_values),
        torch.from_numpy(aux_mask_values),
    )

    members: list[TemporalNNWrapper] = []
    for architecture in architectures:
        for member_seed in seeds:
            torch.manual_seed(member_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)
            rng = np.random.default_rng(member_seed)
            generator = torch.Generator().manual_seed(member_seed)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=generator)
            model = create_temporal_model(architecture, in_dim, len(fault_classes), hidden_dim, dropout).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            swa_model = torch.optim.swa_utils.AveragedModel(model) if use_swa else None
            # At least the last two epochs contribute when two or more are run.
            swa_start = min(max(0, int(epochs * 0.75)), max(0, epochs - 2))
            for epoch in range(epochs):
                model.train()
                for bx, by_bin, by_cls, by_aux, by_aux_mask in loader:
                    bx = augment_cold_start(bx, rng, augmentation_probability).to(device)
                    by_bin, by_cls = by_bin.to(device), by_cls.to(device)
                    by_aux, by_aux_mask = by_aux.to(device), by_aux_mask.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with _amp_context(device, use_amp):
                        r_log, f_log, aux_logits = model(bx, return_aux=True)
                        # Keep loss arithmetic in fp32 even with CUDA bf16 forward.
                        loss = bce_loss(r_log.float(), by_bin)
                        if v9_joint_loss:
                            # P(fault class) = P(event) * P(class | event).
                            event_log = torch.nn.functional.logsigmoid(r_log.float())
                            healthy_log = torch.nn.functional.logsigmoid(-r_log.float())
                            joint = torch.cat([healthy_log[:, None],
                                               event_log[:, None] + f_log.float().log_softmax(1)], dim=1)
                            loss = loss + .4 * torch.nn.functional.nll_loss(joint, torch.where(by_cls >= 0, by_cls + 1, 0))
                            loss = loss + .5 * torch.nn.functional.mse_loss(r_log.float().sigmoid(), by_aux[:, 3])
                        elif (by_cls >= 0).any():
                            loss = loss + 0.55 * ce_loss(f_log.float(), by_cls)
                        if multi_horizon:
                            for col, name in enumerate(aux_names):
                                valid = by_aux_mask[:, col]
                                if not valid.any():
                                    continue
                                prediction = aux_logits[name][valid].float()
                                target = by_aux[valid, col]
                                if name == "log_days_to_fault":
                                    aux_loss = torch.nn.functional.smooth_l1_loss(prediction, target)
                                else:
                                    aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(prediction, target)
                                aux_weight = .5 if v9_joint_loss and name == 'fault_14d' else .15
                                loss = loss + aux_weight * aux_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                scheduler.step()
                if swa_model is not None and epoch >= swa_start:
                    swa_model.update_parameters(model)

            swa_used = swa_model is not None and int(swa_model.n_averaged.item()) > 0
            # Selection is entirely config-driven. Outer-fold labels must never
            # choose an epoch or decide whether the SWA candidate is retained.
            # LayerNorm has no population statistics requiring a BN update.
            inference_model = swa_model.module if swa_used else model
            inference_state = {key: value.detach().cpu().clone() for key, value in inference_model.state_dict().items()}
            members.append(TemporalNNWrapper(
                seq_cols=seq_cols, seq_len=seq_len, scaler_mean=mean_, scaler_std=std_,
                fault_classes=list(fault_classes), state_dict=inference_state, in_dim=in_dim,
                hidden_dim=hidden_dim, architecture=architecture, dropout=dropout, amp=use_amp,
                training_metadata={
                    "seed": member_seed, "swa_used": swa_used,
                    "swa_updates": int(swa_model.n_averaged.item()) if swa_model is not None else 0,
                    "auxiliary_mask_counts": {name: int(mask.sum()) for name, mask in auxiliary_masks.items()},
                    "amp_bf16": use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported(),
                },
            ))
            del optimizer, scheduler, swa_model, model, inference_model
    return TemporalNNEnsemble(members=members)
