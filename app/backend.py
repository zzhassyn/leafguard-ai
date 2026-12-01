"""LeafGuard Predictive Maintenance — Local FastAPI Product Backend.

100% local execution. Serves:
- Industrial RU/KZ Engineer Dashboard (10-second clarity)
- Top-10 riskiest equipment per selected date + filters
- Asset deep-dive: 35d Actual vs Load-Normalized Expected Norm charts, repair markers, SHAP, RU/KZ diagnosis & checklist
- Local RU/KZ Engineer Copilot Chat (Soup GGUF / Ollama / Grounded NLG fallback)
- Live local CSV upload -> instant predictions.csv download
- Printable Maintenance Work Order in the selected language (RU or KK)
"""
from __future__ import annotations

import io
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from llm.inference_local import LocalExplainerEngine
from src.explain import ASSET_TYPE_LABELS, FAULT_META, SENSOR_LABELS, build_fact_json
from src.predict import predict_dataframe
from src.schema import ResolvedSchema
from src.utils import load_config, load_json

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"

class ChatRequest(BaseModel):
    asset_id: str
    date: str
    question: str
    lang: str = "ru"


class AppState:
    def __init__(self) -> None:
        self.cfg: dict[str, Any] = {}
        self.art_dir: Path = ROOT_DIR / "artifacts"
        self.ui_df: pd.DataFrame | None = None
        self.hist_df: pd.DataFrame | None = None
        self.shap_map: dict[str, list[dict[str, Any]]] = {}
        self.schema: ResolvedSchema | None = None
        self.cv_summary: dict[str, Any] = {}
        self.bundle: dict[str, Any] | None = None
        self.explainer: LocalExplainerEngine | None = None

    def load(self) -> None:
        cfg_path = ROOT_DIR / os.environ.get("LEAFGUARD_CONFIG", "configs/ml_config.yaml")
        self.cfg = load_config(cfg_path)
        self.art_dir = ROOT_DIR / os.environ.get("LEAFGUARD_ARTIFACTS", self.cfg["paths"]["artifacts_dir"])

        ui_path = self.art_dir / "ui_bundle.parquet"
        if ui_path.exists():
            self.ui_df = pd.read_parquet(ui_path)
        hist_path = self.art_dir / "ui_history_tail.parquet"
        if hist_path.exists():
            self.hist_df = pd.read_parquet(hist_path)
        shap_path = self.art_dir / "ui_shap_top.json"
        if shap_path.exists():
            self.shap_map = load_json(shap_path)
        schema_path = self.art_dir / "ui_schema.json"
        if schema_path.exists():
            self.schema = ResolvedSchema.from_dict(load_json(schema_path))
        cv_path = self.art_dir / "cv_summary.json"
        if cv_path.exists():
            self.cv_summary = load_json(cv_path)

        llm_cfg = self.cfg.get("llm", {})
        gguf = llm_cfg.get("gguf_path")
        gguf_full = (ROOT_DIR / gguf) if gguf else None
        self.explainer = LocalExplainerEngine(
            gguf_path=gguf_full,
            ollama_model=os.environ.get("LEAFGUARD_OLLAMA_MODEL", llm_cfg.get("ollama_model", "")),
            max_tokens=int(llm_cfg.get("max_tokens", 380)),
            temperature=float(llm_cfg.get("temperature", 0.1)),
        )

    def ensure_loaded(self) -> None:
        if self.ui_df is None:
            self.load()
        if self.ui_df is None or self.schema is None:
            raise HTTPException(
                status_code=503,
                detail="UI artifacts not built yet. Run `python -m src.train` and `python -m src.predict` first.",
            )

    def get_bundle(self) -> dict[str, Any]:
        if self.bundle is None:
            bpath = self.art_dir / "model_bundle.joblib"
            if not bpath.exists():
                raise HTTPException(status_code=503, detail="model_bundle.joblib not found.")
            self.bundle = joblib.load(bpath)
        return self.bundle


STATE = AppState()


def _ai_backend_status() -> dict[str, Any]:
    """Return status without loading model weights or requiring UI artifacts."""
    explainer = STATE.explainer
    if explainer is not None and callable(getattr(explainer, "status", None)):
        return explainer.status()
    return {
        "backend_name": getattr(explainer, "backend_name", "deterministic_grounded"),
        "display_label": "Deterministic SHAP Engine",
        "model_available": False,
        "model_file": None,
        "numeric_guardrail": True,
        "response_stats": {"total": 0, "returned_passed": 0, "returned_pass_rate": None},
    }


def _startup() -> None:
    STATE.load()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    _startup()
    yield


app = FastAPI(title="LeafGuard Predictive Maintenance API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    artifacts_ready = STATE.ui_df is not None and not STATE.ui_df.empty and STATE.schema is not None
    return {
        "status": "ready" if artifacts_ready else "not_ready",
        "artifacts_ready": artifacts_ready,
        "ai_backend": _ai_backend_status(),
    }


def _row_to_fact_and_explanation(row: pd.Series, prefer_llm: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    schema = STATE.schema
    assert schema is not None
    fault_probs = {
        c: float(row[f"prob__{c}"])
        for c in schema.fault_classes
        if f"prob__{c}" in row.index and pd.notna(row[f"prob__{c}"])
    }
    key = f"{row['asset_id']}|{row['date']}"
    shap_factors = STATE.shap_map.get(key, [])
    fact = build_fact_json(
        row=row,
        X_row=row,
        risk_7d=float(row["risk_7d"]),
        display_fault=str(row["display_fault_type"]),
        fault_probs=fault_probs,
        schema=schema,
        shap_factors=shap_factors,
    )
    assert STATE.explainer is not None
    expl = STATE.explainer.explain_asset(fact, prefer_llm=prefer_llm)
    return fact, expl


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/export_shift_csv")
def export_shift_csv(
    date: str = Query(...), top_k: int = Query(default=20, ge=1, le=200), lang: Literal["ru", "kk"] | None = None,
) -> StreamingResponse:
    ov = get_overview(date=date, workshop="ALL", asset_type="ALL", top_k=top_k)
    rows = [
        {
            "rank": x["rank"],
            "date": x["date"],
            "asset_id": x["asset_id"],
            "asset_type": x["asset_type"],
            "workshop": x["workshop"],
            "risk_7d_pct": x["risk_7d_pct"],
            "fault_type": x["fault_type"],
            "fault_name_ru": x["fault_name_ru"],
            "fault_name_kk": x["fault_name_kk"],
            "summary_ru": x["summary_ru"],
            "summary_kk": x["summary_kk"],
        }
        for x in ov["top_assets"]
    ]
    buf = io.StringIO()
    frame = pd.DataFrame(rows)
    if lang:
        other = "kk" if lang == "ru" else "ru"
        frame = frame.drop(columns=[f"fault_name_{other}", f"summary_{other}"], errors="ignore")
    frame.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue().encode("utf-8-sig")]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="leafguard_shift_{date}.csv"'},
    )


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    STATE.ensure_loaded()
    df = STATE.ui_df
    assert df is not None
    dates = sorted(df["date"].unique().tolist())
    # Default date: choose the date with the richest high-risk activity near the middle/end for immediate demo impact
    daily_hi = df.groupby("date")["risk_7d"].apply(lambda s: (s >= 0.5).sum())
    default_date = str(daily_hi.idxmax()) if len(daily_hi) > 0 and daily_hi.max() > 0 else dates[-1]
    return {
        "dates": dates,
        "default_date": default_date,
        "workshops": sorted(df["workshop"].dropna().astype(str).unique().tolist()),
        "asset_types": sorted(df["asset_type"].dropna().astype(str).unique().tolist()),
        "n_rows": int(len(df)),
        "n_assets": int(df["asset_id"].nunique()),
        "llm_backend": STATE.explainer.backend_name if STATE.explainer else "deterministic_grounded",
        "ai_backend": _ai_backend_status(),
        "cv_summary": {
            "oof_metrics": STATE.cv_summary.get("oof_metrics", {}),
            "family_metrics": STATE.cv_summary.get("family_metrics", {}),
            "risk_weights": STATE.cv_summary.get("risk_weights", {}),
            "n_features": STATE.cv_summary.get("n_features", 0),
            "torch_used": STATE.cv_summary.get("torch_used", False),
        },
        "fault_meta": FAULT_META,
        "asset_type_labels": ASSET_TYPE_LABELS,
    }


@app.get("/api/overview")
def get_overview(
    date: str | None = Query(default=None),
    workshop: str = Query(default="ALL"),
    asset_type: str = Query(default="ALL"),
    top_k: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    STATE.ensure_loaded()
    df = STATE.ui_df
    assert df is not None
    dates = sorted(df["date"].unique().tolist())
    sel_date = date if date in dates else dates[-1]

    day_df = df[df["date"] == sel_date].copy()
    if asset_type != "ALL":
        day_df = day_df[day_df["asset_type"].astype(str) == asset_type]

    hi_thr = float(STATE.cfg.get("ui", {}).get("risk_high_threshold", 0.65))
    med_thr = float(STATE.cfg.get("ui", {}).get("risk_medium_threshold", 0.30))
    workshop_summary = [
        {
            "workshop": workshop_name,
            "critical_count": int((group["risk_7d"] >= hi_thr).sum()),
            "elevated_count": int(((group["risk_7d"] >= med_thr) & (group["risk_7d"] < hi_thr)).sum()),
            "total_monitored": int(len(group)),
        }
        for workshop_name, group in day_df.groupby(day_df["workshop"].astype(str), sort=True)
    ]
    if workshop != "ALL":
        day_df = day_df[day_df["workshop"].astype(str) == workshop]
    day_df = day_df.sort_values("risk_7d", ascending=False).reset_index(drop=True)

    n_critical = int((day_df["risk_7d"] >= hi_thr).sum())
    n_elevated = int(((day_df["risk_7d"] >= med_thr) & (day_df["risk_7d"] < hi_thr)).sum())
    n_total = int(len(day_df))

    risky_faults = day_df.loc[day_df["risk_7d"] >= med_thr, "display_fault_type"]
    top_threat = str(risky_faults.value_counts().idxmax()) if len(risky_faults) > 0 else "healthy"

    top_items = []
    for rank, (_, row) in enumerate(day_df.head(top_k).iterrows(), start=1):
        fact, expl = _row_to_fact_and_explanation(row, prefer_llm=False)
        r = float(row["risk_7d"])
        severity = "critical" if r >= hi_thr else ("elevated" if r >= med_thr else "normal")
        top_items.append(
            {
                "rank": rank,
                "asset_id": fact["asset_id"],
                "asset_type": fact["asset_type"],
                "asset_type_ru": fact["asset_type_ru"],
                "asset_type_kk": fact["asset_type_kk"],
                "workshop": fact["workshop"],
                "date": fact["date"],
                "risk_7d": fact["risk_7d"],
                "risk_7d_pct": fact["risk_7d_pct"],
                "severity": severity,
                "fault_type": fact["fault_type"],
                "fault_name_ru": expl["fault_name_ru"],
                "fault_name_kk": expl["fault_name_kk"],
                "short_ru": expl["short_ru"],
                "short_kk": expl["short_kk"],
                "summary_ru": expl["summary_ru"],
                "summary_kk": expl["summary_kk"],
                "days_since_repair": fact["days_since_repair"],
                "load_pct": fact["load_pct"],
                "top_deviations": fact["top_deviations"][:2],
            }
        )

    # Fault distribution across risky units for mini chart
    fault_dist = (
        day_df.loc[day_df["risk_7d"] >= med_thr, "display_fault_type"].value_counts().to_dict()
    )

    return {
        "date": sel_date,
        "ai_backend": _ai_backend_status(),
        "workshop_summary": workshop_summary,
        "risk_thresholds": {"critical": hi_thr, "elevated": med_thr},
        "kpis": {
            "critical_count": n_critical,
            "elevated_count": n_elevated,
            "total_monitored": n_total,
            "top_threat_code": top_threat,
            "top_threat_ru": FAULT_META.get(top_threat, FAULT_META["healthy"])["name_ru"],
            "top_threat_kk": FAULT_META.get(top_threat, FAULT_META["healthy"])["name_kk"],
        },
        "fault_distribution": fault_dist,
        "top_assets": top_items,
    }


@app.get("/api/asset/{asset_id}")
def get_asset_detail(
    asset_id: str,
    date: str = Query(...),
    window: int = Query(default=35, ge=7, le=120),
    use_llm: bool = Query(default=True),
) -> dict[str, Any]:
    STATE.ensure_loaded()
    df = STATE.ui_df
    schema = STATE.schema
    assert df is not None and schema is not None

    sub = df[(df["asset_id"] == asset_id) & (df["date"] == date)]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found on date {date}")

    row = sub.iloc[0]
    fact, expl = _row_to_fact_and_explanation(row, prefer_llm=use_llm)

    # Build strictly causal 35-day history (combining train tail + test strictly <= selected date!)
    asset_test = df[(df["asset_id"] == asset_id) & (df["date"] <= date)].copy()
    if STATE.hist_df is not None:
        asset_hist = STATE.hist_df[(STATE.hist_df["asset_id"] == asset_id) & (STATE.hist_df["date"] < asset_test["date"].min())].copy()
        common_cols = [c for c in asset_test.columns if c in asset_hist.columns]
        if not asset_hist.empty:
            hist_combined = pd.concat([asset_hist[common_cols], asset_test], ignore_index=True)
        else:
            hist_combined = asset_test
    else:
        hist_combined = asset_test

    hist_combined = hist_combined.sort_values("date").tail(window).reset_index(drop=True)

    # Identify repair reset dates for the vertical markers on the chart
    dsr_col = schema.col("days_since_repair")
    repair_dates: list[str] = []
    if dsr_col and dsr_col in hist_combined.columns:
        dsr_vals = hist_combined[dsr_col].to_numpy(dtype=float)
        for i in range(len(dsr_vals)):
            if np.isfinite(dsr_vals[i]) and (dsr_vals[i] == 0 or (i > 0 and np.isfinite(dsr_vals[i - 1]) and dsr_vals[i] < dsr_vals[i - 1])):
                repair_dates.append(str(hist_combined.iloc[i]["date"]))

    # Prepare clean time-series dict for Plotly
    series_dates = hist_combined["date"].astype(str).tolist()
    risk_series = [
        round(float(v) * 100.0, 1) if pd.notna(v) else None
        for v in hist_combined.get("risk_7d", pd.Series([np.nan] * len(hist_combined)))
    ]
    sensor_series: dict[str, dict[str, Any]] = {}
    for role in schema.primary_sensor_roles:
        col = schema.col(role)
        if not col or col not in hist_combined.columns:
            continue
        vals = hist_combined[col]
        if vals.isna().all():
            continue
        exp_col = f"exp__{col}"
        exp_vals = hist_combined[exp_col] if exp_col in hist_combined.columns else pd.Series([np.nan] * len(hist_combined))
        smeta = SENSOR_LABELS.get(role, {"ru": col, "kk": col, "unit": ""})
        sensor_series[role] = {
            "name_ru": smeta["ru"],
            "name_kk": smeta["kk"],
            "unit": smeta["unit"],
            "actual": [round(float(v), 3) if pd.notna(v) else None for v in vals],
            "expected": [round(float(v), 3) if pd.notna(v) else None for v in exp_vals],
        }

    # Also expose load_pct & ambient_temp context curve
    load_col = schema.col("load_pct")
    load_series = (
        [round(float(v), 1) if pd.notna(v) else None for v in hist_combined[load_col]]
        if load_col and load_col in hist_combined.columns
        else []
    )

    return {
        "fact": fact,
        "explanation": expl,
        "ai_backend": _ai_backend_status(),
        "history": {
            "dates": series_dates,
            "risk_pct": risk_series,
            "load_pct": load_series,
            "repair_dates": repair_dates,
            "sensors": sensor_series,
        },
    }


@app.post("/api/chat")
def engineer_chat(req: ChatRequest) -> dict[str, Any]:
    STATE.ensure_loaded()
    df = STATE.ui_df
    assert df is not None and STATE.explainer is not None

    sub = df[(df["asset_id"] == req.asset_id) & (df["date"] == req.date)]
    if sub.empty:
        raise HTTPException(status_code=404, detail="Asset/date not found")

    fact, _ = _row_to_fact_and_explanation(sub.iloc[0], prefer_llm=False)
    answer = STATE.explainer.answer_engineer_question(req.question, fact, lang=req.lang)
    return {**answer, "ai_backend": _ai_backend_status()}


WORK_ORDER_COPY = {
    "title": ("НАРЯД НА ПРЕДИКТИВНЫЙ ОСМОТР", "АЛДЫН АЛА ТЕКСЕРУ ТАПСЫРМАСЫ"),
    "print": ("Печать / Сохранить PDF", "Басып шығару / PDF ретінде сақтау"),
    "asset": ("Агрегат", "Жабдық"),
    "workshop": ("Цех", "Цех"),
    "forecast_date": ("Дата прогноза", "Болжам күні"),
    "days_since_repair": ("Дней после ремонта", "Жөндеуден бері өткен күндер"),
    "risk": ("Риск отказа на 7 дней", "7 күндік ақау қаупі"),
    "fault": ("Вероятный отказ", "Ықтимал ақау"),
    "urgency": ("Срочность", "Жеделдік"),
    "readings": ("Показания датчиков и норма при текущей нагрузке", "Датчик көрсеткіштері және ағымдағы жүктемеге сай қалыпты мән"),
    "sensor": ("Датчик", "Датчик"),
    "actual": ("Показание", "Өлшенген мән"),
    "expected": ("Норма", "Қалыпты мән"),
    "deviation": ("Отклонение", "Ауытқу"),
    "trend": ("Изменение за 7 дней", "7 күндегі өзгеріс"),
    "checklist": ("Чек-лист бригады", "Бригаданың тексеру тізімі"),
    "footer": (
        "Сформировано локально в LeafGuard. Данные получены из показаний датчиков и прогноза модели.",
        "LeafGuard жүйесінде жергілікті түрде жасалды. Деректер датчик көрсеткіштері мен модель болжамынан алынды.",
    ),
}


@app.get("/api/report/{asset_id}", response_class=HTMLResponse)
def printable_work_order(
    asset_id: str, date: str = Query(...), lang: Literal["ru", "kk"] = "ru"
) -> HTMLResponse:
    """Printable maintenance work order in a single language."""
    detail = get_asset_detail(asset_id=asset_id, date=date, window=14, use_llm=False)
    fact = detail["fact"]
    expl = detail["explanation"]

    labels = {key: pair[lang == "kk"] for key, pair in WORK_ORDER_COPY.items()}
    dev_rows = []
    for deviation in fact["top_deviations"]:
        unit = deviation["unit"]
        unit = escape("м³/сағ" if lang == "kk" and unit == "м³/ч" else unit)
        dev_rows.append(
            f"<tr><td>{escape(deviation[f'name_{lang}'])}</td>"
            f"<td><b>{deviation['actual']} {unit}</b></td>"
            f"<td>{deviation['expected_norm']} {unit}</td>"
            f"<td>{deviation['delta_abs']:+} ({deviation['delta_pct']:+}%)</td>"
            f"<td>{deviation['trend_7d']:+} {unit}</td></tr>"
        )
    checklist = "".join(
        f'<li><span class="chk-box" aria-hidden="true"></span><span>{escape(step)}</span></li>'
        for step in expl[f"checklist_{lang}"]
    )
    workshop = str(fact["workshop"]).removeprefix("Workshop_")
    asset = escape(str(fact["asset_id"]))
    forecast_date = escape(str(fact["date"]))

    html = f"""<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><title>{labels['title']} — {asset} ({forecast_date})</title>
<style>
  @font-face {{ font-family: Manrope; src: url("/static/fonts/manrope.ttf") format("truetype"); font-weight: 400 800; }}
  body {{ font: 500 13px/1.5 Manrope, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #111418; max-width: 860px; margin: 24px auto; padding: 0 16px; }}
  h1 {{ font-size: 19px; letter-spacing: -0.02em; border-bottom: 1px solid #111418; padding-bottom: 8px; margin: 0 0 14px; }}
  h3 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #4a525d; margin: 16px 0 8px; }}
  .grid {{ display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 12px; margin: 12px 0; }}
  .box {{ border: 1px solid #d0d5dd; border-radius: 6px; padding: 11px 13px; background: #ffffff; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 14px; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ border: 1px solid #d0d5dd; padding: 6px 9px; text-align: left; }}
  th {{ background: #f4f5f7; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #4a525d; }}
  ul {{ list-style: none; padding: 0; margin: 8px 0 0; }}
  li {{ display: flex; align-items: flex-start; gap: 8px; padding: 4px 0; border-bottom: 1px solid #eef1f4; }}
  li:last-child {{ border-bottom: 0; }}
  .chk-box {{ flex: none; width: 12px; height: 12px; margin-top: 3px; border: 1.2px solid #4a525d; border-radius: 2px; }}
  .risk {{ color: #c23b2b; font-weight: 800; font-size: 18px; font-variant-numeric: tabular-nums; }}
  @media print {{ .no-print {{ display: none; }} }}
</style></head><body>
<div class="no-print" style="margin-bottom:12px;">
  <button onclick="window.print()" style="padding:7px 14px;background:#0f6e66;color:#fff;border:0;border-radius:5px;font:600 12.5px/1 Manrope,sans-serif;cursor:pointer;">{labels['print']}</button>
</div>
<h1>{labels['title']}</h1>
<div class="grid">
  <div class="box">
    <div><b>{labels['asset']}:</b> {asset} ({escape(fact[f'asset_type_{lang}'])})</div>
    <div><b>{labels['workshop']}:</b> {escape(workshop)} · <b>{labels['forecast_date']}:</b> {forecast_date}</div>
    <div><b>{labels['days_since_repair']}:</b> {fact['days_since_repair'] if fact['days_since_repair'] is not None else '—'}</div>
  </div>
  <div class="box">
    <div><b>{labels['risk']}:</b> <span class="risk">{fact['risk_7d_pct']}%</span></div>
    <div><b>{labels['fault']}:</b> {escape(expl[f'fault_name_{lang}'])}</div>
  </div>
</div>
<div class="box" style="margin-bottom:12px;">
  <div>{escape(expl[f'summary_{lang}'])}</div>
  <div style="margin-top:6px;"><b>{labels['urgency']}:</b> {escape(expl[f'urgency_{lang}'])}</div>
</div>
<h3>{labels['readings']}</h3>
<table><thead><tr><th>{labels['sensor']}</th><th>{labels['actual']}</th><th>{labels['expected']}</th><th>{labels['deviation']}</th><th>{labels['trend']}</th></tr></thead><tbody>{''.join(dev_rows)}</tbody></table>
<div class="box"><b>{labels['checklist']}</b><ul>{checklist}</ul></div>
<p style="margin-top:24px;font-size:12px;color:#6b7280;">{labels['footer']}</p>
</body></html>"""
    return HTMLResponse(content=html)


@app.post("/api/predict_csv")
async def predict_uploaded_csv(file: UploadFile = File(...)) -> JSONResponse:
    """Run 100% local live inference on an uploaded CSV matching the sensor schema."""
    bundle = STATE.get_bundle()
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot parse CSV: {e}")

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty")

    pred_df, _, _, _ = predict_dataframe(df, bundle, history_df=None)
    top10 = pred_df.sort_values("risk_7d", ascending=False).head(10).to_dict(orient="records")
    csv_text = pred_df.to_csv(index=False)
    return JSONResponse(
        {
            "n_rows": int(len(pred_df)),
            "mean_risk": round(float(pred_df["risk_7d"].mean()), 4),
            "max_risk": round(float(pred_df["risk_7d"].max()), 4),
            "top10": top10,
            "predictions_csv": csv_text,
        }
    )
