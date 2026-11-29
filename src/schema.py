from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# Flexible alias table so the pipeline adapts cleanly to the official starter CSVs
# as soon as they drop in, even if column names vary slightly.
COLUMN_ALIASES: dict[str, list[str]] = {
    "row_id": ["row_id", "id", "index", "sample_id"],
    "asset_id": ["asset_id", "equipment_id", "device_id", "unit_id", "machine_id"],
    "asset_type": ["asset_type", "equipment_type", "type", "device_type", "machine_type"],
    "date": ["date", "day", "timestamp", "dt", "event_date"],
    "target": ["fault_7d", "fault_type", "target", "label", "y"],
    "workshop": ["workshop", "shop", "plant_area", "site", "department", "ceh"],
    "nominal_power": ["nominal_power_kw", "nominal_power", "rated_power", "power_kw", "power"],
    "nominal_current": ["nominal_current_a", "nominal_current", "rated_current_a", "rated_current"],
    "nominal_rpm": ["nominal_rpm", "rated_rpm", "nom_rpm"],
    "commission_date": ["commissioning_date", "commission_date", "install_date", "start_date", "commissioned_at", "in_service_date"],
    "days_since_repair": [
        "days_since_repair",
        "days_since_last_repair",
        "days_since_maintenance",
        "since_repair_days",
        "repair_days_ago",
    ],
    "load_pct": ["load_pct", "load_percent", "load", "load_ratio"],
    "rpm": ["rpm", "speed_rpm", "rotation_speed", "shaft_rpm", "speed"],
    "ambient_temp": ["ambient_temp_c", "ambient_temp", "ambient_temperature", "env_temp", "temp_ambient", "outside_temp"],
    "current": ["current_a", "current", "motor_current", "amps", "current_amp"],
    "starts": ["starts", "num_starts", "start_count", "n_starts", "starts_count"],
    "operating_hours": ["operating_hours", "run_hours", "work_hours", "hours_run", "runtime_hours"],
    "bearing_temp_mean": [
        "bearing_temp_mean_c",
        "bearing_temp_mean",
        "bearing_temp_avg",
        "temp_bearing_mean",
        "bearing_temp",
        "t_bearing_mean",
    ],
    "bearing_temp_max": [
        "bearing_temp_max_c",
        "bearing_temp_max",
        "temp_bearing_max",
        "t_bearing_max",
        "bearing_temp_peak",
    ],
    "winding_temp_mean": [
        "winding_temp_mean_c",
        "winding_temp_mean",
        "winding_temp_avg",
        "temp_winding_mean",
        "winding_temp",
        "t_winding_mean",
    ],
    "winding_temp_max": [
        "winding_temp_max_c",
        "winding_temp_max",
        "temp_winding_max",
        "t_winding_max",
        "winding_temp_peak",
    ],
    "coupling_temp": [
        "coupling_temp_c",
        "coupling_temp",
        "coupling_temp_mean_c",
        "temp_coupling",
    ],
    "vib_mean": [
        "vibration_mean_mm_s",
        "vib_mean",
        "vibration_mean",
        "vibration_avg",
        "vib_rms",
        "vibration_rms",
        "vib_avg",
    ],
    "vib_max": [
        "vibration_max_mm_s",
        "vib_max",
        "vibration_max",
        "vibration_peak",
        "vib_peak",
    ],
    "vib_1x": [
        "vibration_1x_mm_s",
        "vib_1x",
        "vibration_1x",
        "vib_band_1x",
        "vib_low",
        "vib_band_low",
        "vibration_low",
        "vib_freq_1x",
    ],
    "vib_2x": [
        "vibration_2x_mm_s",
        "vib_2x",
        "vibration_2x",
        "vib_band_2x",
        "vib_mid",
        "vib_band_mid",
        "vibration_mid",
        "vib_freq_2x",
    ],
    "vib_hf": [
        "vibration_high_mm_s",
        "vibration_hf_g",
        "vib_hf_g",
        "vib_hf",
        "vibration_hf",
        "vib_high",
        "vib_band_high",
        "vibration_high",
        "vib_band_hf",
        "vib_freq_hf",
    ],
    "pressure": ["pressure_bar", "pressure", "discharge_pressure", "pump_pressure", "pressure_mean"],
    "flow": ["flow_m3_h", "flow", "flow_rate", "flow_m3h", "pump_flow", "flow_mean"],
}


@dataclass
class ResolvedSchema:
    mapping: dict[str, str] = field(default_factory=dict)
    extra_numeric_sensors: list[str] = field(default_factory=list)
    healthy_label: str = "healthy"
    fault_classes: list[str] = field(default_factory=list)

    def col(self, canonical: str) -> str | None:
        return self.mapping.get(canonical)

    def has(self, canonical: str) -> bool:
        return canonical in self.mapping and self.mapping[canonical] is not None

    @property
    def primary_sensor_roles(self) -> list[str]:
        candidates = [
            "bearing_temp_mean",
            "bearing_temp_max",
            "winding_temp_mean",
            "winding_temp_max",
            "coupling_temp",
            "vib_mean",
            "vib_max",
            "vib_1x",
            "vib_2x",
            "vib_hf",
            "current",
            "pressure",
            "flow",
        ]
        return [c for c in candidates if self.has(c)]

    @property
    def primary_sensor_cols(self) -> list[str]:
        cols = [self.mapping[r] for r in self.primary_sensor_roles]
        for c in self.extra_numeric_sensors:
            if c not in cols:
                cols.append(c)
        return cols

    @property
    def context_cols(self) -> list[str]:
        roles = [
            "load_pct",
            "rpm",
            "ambient_temp",
            "starts",
            "operating_hours",
            "nominal_power",
            "nominal_current",
            "nominal_rpm",
        ]
        return [self.mapping[r] for r in roles if self.has(r)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapping": self.mapping,
            "extra_numeric_sensors": self.extra_numeric_sensors,
            "healthy_label": self.healthy_label,
            "fault_classes": self.fault_classes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResolvedSchema":
        return cls(
            mapping=dict(data.get("mapping", {})),
            extra_numeric_sensors=list(data.get("extra_numeric_sensors", [])),
            healthy_label=data.get("healthy_label", "healthy"),
            fault_classes=list(data.get("fault_classes", [])),
        )


def resolve_schema(df: pd.DataFrame, cfg: dict[str, Any]) -> ResolvedSchema:
    cols = list(df.columns)
    lower_to_actual = {c.lower().strip(): c for c in cols}
    cfg_schema = cfg.get("schema", {})

    mapping: dict[str, str] = {}
    used_actual: set[str] = set()

    for canonical, aliases in COLUMN_ALIASES.items():
        preferred = cfg_schema.get(canonical)
        candidates = ([preferred] if preferred else []) + aliases
        for cand in candidates:
            if cand is None:
                continue
            key = cand.lower().strip()
            if key in lower_to_actual and lower_to_actual[key] not in used_actual:
                actual = lower_to_actual[key]
                mapping[canonical] = actual
                used_actual.add(actual)
                break

    # Detect any additional numeric sensor columns automatically (e.g., extra vib bands, coupling_temp, pressure_std)
    non_sensor_roles = {
        "row_id",
        "asset_id",
        "asset_type",
        "date",
        "target",
        "workshop",
        "nominal_power",
        "nominal_current",
        "nominal_rpm",
        "commission_date",
        "days_since_repair",
        "load_pct",
        "rpm",
        "ambient_temp",
        "starts",
        "operating_hours",
    }
    reserved_actual = {mapping[r] for r in non_sensor_roles if r in mapping}
    # An additional alias can coexist with the canonical ID/target column.
    # It is still an identifier/label, never an automatically detected sensor.
    reserved_aliases = {
        alias for role in ("asset_id", "row_id", "target", "workshop")
        for alias in COLUMN_ALIASES[role]
    }
    extra_numeric: list[str] = []
    for c in cols:
        if c in used_actual or c in reserved_actual or c.lower().strip() in reserved_aliases:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            extra_numeric.append(c)

    healthy_label = str(cfg_schema.get("healthy_label", "healthy"))
    fault_classes = list(cfg.get("fault_classes", []))
    target_col = mapping.get("target")
    if target_col and target_col in df.columns:
        observed = [
            str(v)
            for v in df[target_col].dropna().unique().tolist()
            if str(v) != healthy_label
        ]
        # Preserve configured ordering, append any unexpected observed classes
        ordered = [c for c in fault_classes if c in observed]
        for c in sorted(observed):
            if c not in ordered:
                ordered.append(c)
        if ordered:
            fault_classes = ordered

    return ResolvedSchema(
        mapping=mapping,
        extra_numeric_sensors=extra_numeric,
        healthy_label=healthy_label,
        fault_classes=fault_classes,
    )


def merge_assets(df: pd.DataFrame, assets_df: pd.DataFrame | None, cfg: dict[str, Any]) -> pd.DataFrame:
    if assets_df is None or assets_df.empty:
        return df.copy()
    asset_col = None
    for cand in [cfg.get("schema", {}).get("asset_id")] + COLUMN_ALIASES["asset_id"]:
        if cand and cand in df.columns and cand in assets_df.columns:
            asset_col = cand
            break
    if asset_col is None:
        return df.copy()

    # Only bring columns from assets.csv that aren't already present in df
    extra_cols = [c for c in assets_df.columns if c == asset_col or c not in df.columns]
    merged = df.merge(assets_df[extra_cols].drop_duplicates(subset=[asset_col]), on=asset_col, how="left")
    return merged
