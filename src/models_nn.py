"""PyTorch Causal Multi-Scale 1D-CNN + Unidirectional GRU Dual-Head Temporal Network.

Strictly causal: for each row (asset_id, date t), feeds ONLY the sequence of days
[t - seq_len + 1 .. t] inside the same repair cycle (left-padded with zeros).
Trains cleanly on RTX 3050 4 GB VRAM in minutes, adding orthogonal temporal representations
to the GBDT ensemble!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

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
        target_assets = set(df[aid_col].unique())
        min_dt = pd.to_datetime(df[date_col]).min()
        h_mask = (history_df[aid_col].isin(target_assets) & (pd.to_datetime(history_df[date_col]) < min_dt)).to_numpy(dtype=bool)
        h_df = history_df.iloc[h_mask].copy()
        h_X = history_X.iloc[h_mask][seq_cols].copy()
        h_df["__is_target__"] = False
        h_df["__orig_pos__"] = -1

        t_df = df.copy()
        t_df["__is_target__"] = True
        t_df["__orig_pos__"] = np.arange(len(t_df))
        t_X = X_features[seq_cols].copy()

        common = [c for c in [aid_col, date_col, dsr_col, "__is_target__", "__orig_pos__"] if c and c in t_df.columns and c in h_df.columns]
        meta = pd.concat([h_df[common], t_df[common]], ignore_index=True)
        feat_mat = pd.concat([h_X, t_X], ignore_index=True).to_numpy(dtype=np.float32)
    else:
        meta = df[[c for c in [aid_col, date_col, dsr_col] if c and c in df.columns]].copy().reset_index(drop=True)
        meta["__is_target__"] = True
        meta["__orig_pos__"] = np.arange(len(meta))
        feat_mat = X_features[seq_cols].to_numpy(dtype=np.float32)

    # Standardize strictly using train statistics
    if scaler_mean is None or scaler_std is None:
        with np.errstate(all="ignore"):
            scaler_mean = np.nanmean(feat_mat, axis=0)
            scaler_std = np.nanstd(feat_mat, axis=0)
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

    if dsr_col and dsr_col in meta.columns:
        repair_age = pd.to_numeric(meta[dsr_col], errors="coerce")
        dsr = repair_age.to_numpy(dtype=np.float32, na_value=np.nan)
        prev_dsr = repair_age.groupby(meta[aid_col]).shift(1).to_numpy(dtype=np.float32, na_value=np.nan)
        resets = np.where(np.isfinite(prev_dsr) & np.isfinite(dsr) & (dsr < prev_dsr), 1, 0)
        cycle_id = pd.Series(resets).groupby(meta[aid_col]).cumsum().to_numpy(dtype=np.int32)
        keys = meta[aid_col].astype(str) + "__c" + pd.Series(cycle_id).astype(str)
    else:
        keys = meta[aid_col].astype(str)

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
        model = CausalTemporalDualNet(self.in_dim, len(self.fault_classes), self.hidden_dim).to(device)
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
                r_log, f_log = model(bx)
                risks.append(torch.sigmoid(r_log).cpu().numpy())
                faults.append(torch.softmax(f_log, dim=-1).cpu().numpy())
        return np.concatenate(risks, axis=0), np.concatenate(faults, axis=0)


def select_sequence_columns(X: pd.DataFrame, schema: ResolvedSchema | None = None) -> list[str]:
    """Select compact, high-signal per-day features for the temporal sequence network."""
    excluded_roles = ("asset_id", "row_id", "target", "workshop")
    excluded_columns = {alias for role in excluded_roles for alias in COLUMN_ALIASES[role]}
    if schema is not None:
        excluded_columns.update(schema.col(role).lower() for role in excluded_roles if schema.col(role))
    candidates = [column for column in X.columns if column.lower().removeprefix("raw__") not in excluded_columns]
    selected = []
    for c in candidates:
        if (
            c.startswith("z__")
            or c.startswith("res__")
            or c.startswith("phys__")
            or c.startswith("global__")
            or c.startswith("is_type_")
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
) -> TemporalNNWrapper | None:
    if not TORCH_AVAILABLE or not cfg.get("models", {}).get("use_temporal_nn", True):
        return None

    from sklearn.metrics import average_precision_score
    from src.models_gbdt import build_smooth_proximity_target

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    m_cfg = cfg.get("models", {})
    seq_len = int(m_cfg.get("nn_seq_len", 21))
    epochs = int(m_cfg.get("nn_epochs", 14))
    batch_size = int(m_cfg.get("nn_batch_size", 256))
    lr = float(m_cfg.get("nn_lr", 0.0015))

    seq_cols = select_sequence_columns(X_train, schema)
    fault_classes = schema.fault_classes
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}

    X_seq_tr, mean_, std_ = build_causal_sequences(train_df, X_train, seq_cols, schema, seq_len=seq_len)
    y_bin_tr = (y_train_str != schema.healthy_label).astype(np.float32)
    y_prox_tr, _ = build_smooth_proximity_target(train_df, y_train_str, schema, sharp=True)
    y_cls_tr = np.array([fault_to_idx.get(c, -100) for c in y_train_str], dtype=np.int64)

    has_val = val_df is not None and X_val is not None and y_val_str is not None
    if has_val:
        X_seq_va, _, _ = build_causal_sequences(
            val_df,
            X_val,
            seq_cols,
            schema,
            seq_len=seq_len,
            history_df=train_df,
            history_X=X_train,
            scaler_mean=mean_,
            scaler_std=std_,
        )
        y_bin_va = (y_val_str != schema.healthy_label).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = X_seq_tr.shape[2]
    model = CausalTemporalDualNet(in_dim=in_dim, n_fault_classes=len(fault_classes), hidden_dim=96).to(device)

    pos_cnt = max(1.0, float(y_bin_tr.sum()))
    neg_cnt = max(1.0, float(len(y_bin_tr) - pos_cnt))
    pos_weight = torch.tensor([min(12.0, float(np.sqrt(neg_cnt / pos_cnt)))], device=device)

    # Balanced class weights for fault classification head
    cls_counts = np.bincount(y_cls_tr[y_cls_tr >= 0], minlength=len(fault_classes)).astype(np.float32)
    cls_w = np.where(cls_counts > 0, cls_counts.sum() / (len(fault_classes) * np.maximum(cls_counts, 1.0)), 1.0)
    cls_w = np.clip(cls_w, 0.2, 8.0)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=device), ignore_index=-100, label_smoothing=0.04)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    prox_loss = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds = TensorDataset(
        torch.from_numpy(X_seq_tr),
        torch.from_numpy(y_bin_tr),
        torch.from_numpy(y_prox_tr),
        torch.from_numpy(y_cls_tr),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_ap = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        for bx, by_bin, by_prox, by_cls in loader:
            # Cold-start augmentation (22% of batch): randomly mask oldest days so GRU excels on Workshop_5 days 0..14!
            if seq_len > 4:
                aug_mask = rng.random(len(bx)) < 0.22
                if aug_mask.any():
                    bx = bx.clone()
                    for idx_b in np.flatnonzero(aug_mask):
                        keep = int(rng.integers(1, min(14, seq_len)))
                        bx[idx_b, : seq_len - keep, :] = 0.0
            bx = bx.to(device)
            by_bin = by_bin.to(device)
            by_prox = by_prox.to(device)
            by_cls = by_cls.to(device)
            optimizer.zero_grad()
            r_log, f_log = model(bx)
            loss_r = 0.65 * bce_loss(r_log, by_bin) + 2.5 * prox_loss(torch.sigmoid(r_log), by_prox)
            if (by_cls >= 0).any():
                loss_f = ce_loss(f_log, by_cls)
                loss = loss_r + 0.55 * loss_f
            else:
                loss = loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if has_val and y_bin_va.sum() > 0:
            model.eval()
            va_preds = []
            with torch.no_grad():
                for i in range(0, len(X_seq_va), 512):
                    bx = torch.from_numpy(X_seq_va[i : i + 512]).to(device)
                    r_log, _ = model(bx)
                    va_preds.append(torch.sigmoid(r_log).cpu().numpy())
            ap = float(average_precision_score(y_bin_va, np.concatenate(va_preds)))
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return TemporalNNWrapper(
        seq_cols=seq_cols,
        seq_len=seq_len,
        scaler_mean=mean_,
        scaler_std=std_,
        fault_classes=fault_classes,
        state_dict=best_state,
        in_dim=in_dim,
        hidden_dim=96,
    )
