"""Export a purely static, zero-secret LeafGuard Dashboard + Executive Deck bundle for GitHub Pages.

Runs strictly against isolated sandbox/synthetic artifacts (never reads private hackathon CSVs).
The live FastAPI codebase (`app/static/index.html`, `app/backend.py`) remains completely untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATIC_ADAPTER_JS = r"""(() => {
  const DATA_PROMISE = fetch('./demo-data.json').then((r) => {
    if (!r.ok) throw new Error('Failed to load static demo data');
    return r.json();
  });

  function esc(v) {
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function jsonResponse(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }

  function buildOverview(data, params) {
    const dates = data.meta.dates || [];
    const reqDate = params.get('date');
    const selDate = dates.includes(reqDate) ? reqDate : (data.meta.default_date || dates[dates.length - 1]);
    const workshop = params.get('workshop') || 'ALL';
    const assetType = params.get('asset_type') || 'ALL';
    const topK = Math.max(1, Math.min(50, Number(params.get('top_k') || 10)));

    const hi = data.thresholds.critical;
    const med = data.thresholds.elevated;
    const allDay = data.days[selDate] || [];

    const byType = assetType === 'ALL' ? allDay : allDay.filter((r) => r.asset_type === assetType);
    const wsMap = new Map();
    for (const r of byType) {
      if (!wsMap.has(r.workshop)) {
        wsMap.set(r.workshop, { workshop: r.workshop, critical_count: 0, elevated_count: 0, total_monitored: 0 });
      }
      const g = wsMap.get(r.workshop);
      g.total_monitored += 1;
      if (r.risk_7d >= hi) g.critical_count += 1;
      else if (r.risk_7d >= med) g.elevated_count += 1;
    }
    const workshopSummary = [...wsMap.values()].sort((a, b) => a.workshop.localeCompare(b.workshop));

    const filtered = (workshop === 'ALL' ? byType : byType.filter((r) => r.workshop === workshop))
      .slice()
      .sort((a, b) => b.risk_7d - a.risk_7d);

    let criticalCount = 0;
    let elevatedCount = 0;
    const faultCounts = {};
    for (const r of filtered) {
      if (r.risk_7d >= hi) criticalCount += 1;
      else if (r.risk_7d >= med) elevatedCount += 1;
      if (r.risk_7d >= med) {
        faultCounts[r.fault_type] = (faultCounts[r.fault_type] || 0) + 1;
      }
    }

    let topThreat = 'healthy';
    let topThreatCnt = -1;
    for (const [code, cnt] of Object.entries(faultCounts)) {
      if (cnt > topThreatCnt) {
        topThreatCnt = cnt;
        topThreat = code;
      }
    }
    const faultMeta = data.meta.fault_meta || {};
    const topMeta = faultMeta[topThreat] || faultMeta.healthy || { name_ru: 'Норма', name_kk: 'Қалыпты' };

    const topAssets = filtered.slice(0, topK).map((r, idx) => ({
      ...r,
      rank: idx + 1,
    }));

    return {
      date: selDate,
      ai_backend: data.health.ai_backend,
      workshop_summary: workshopSummary,
      risk_thresholds: { critical: hi, elevated: med },
      kpis: {
        critical_count: criticalCount,
        elevated_count: elevatedCount,
        total_monitored: filtered.length,
        top_threat_code: topThreat,
        top_threat_ru: topMeta.name_ru,
        top_threat_kk: topMeta.name_kk,
      },
      fault_distribution: faultCounts,
      top_assets: topAssets,
    };
  }

  function answerStaticChat(detail, question, lang) {
    const q = (question || '').toLowerCase();
    const { fact, explanation: expl } = detail;
    const kk = lang === 'kk';
    const devs = (fact.top_deviations || []).slice(0, 3);
    const devText = devs
      .map((d) => {
        const nm = kk ? d.name_kk : d.name_ru;
        const unit = kk && d.unit === 'м³/ч' ? 'м³/сағ' : d.unit;
        const sgn = d.delta_abs >= 0 ? '+' : '';
        return `${nm}: ${d.actual} ${unit} (${kk ? 'норма' : 'норма'} ${d.expected_norm}, ${sgn}${d.delta_pct}%)`;
      })
      .join('; ');
    const checklist = (kk ? expl.checklist_kk : expl.checklist_ru) || [];
    const checksText = checklist.map((s, i) => `${i + 1}) ${s}`).join(' ');

    let answer;
    if (/чек|провер|істе|тексер|бригад|what/.test(q)) {
      answer = kk
        ? `${expl.urgency_kk}. «${expl.fault_name_kk}» (${fact.risk_7d_pct}%). Тексеру жоспары: ${checksText}`
        : `${expl.urgency_ru}. Вероятный класс: «${expl.fault_name_ru}» (риск ${fact.risk_7d_pct}%). Что проверить: ${checksText}`;
    } else if (/отклон|датчик|показан|ауытқ|көрсетк|sensor/.test(q)) {
      answer = kk
        ? `${fact.asset_id} (${fact.date}) негізгі ауытқулар: ${devText}.`
        : `Ключевые отклонения по ${fact.asset_id} (${fact.date}): ${devText}.`;
    } else {
      answer = kk
        ? `${expl.summary_kk}\n${expl.urgency_kk}. ${checksText}`
        : `${expl.summary_ru}\nСрочность: ${expl.urgency_ru}. ${checksText}`;
    }

    return {
      answer,
      source: 'deterministic_grounded',
      grounding_verified: true,
    };
  }

  function buildWorkOrderHtml(data, assetId, date, lang) {
    const key = `${assetId}|${date}`;
    const detail = data.details[key];
    if (!detail) return '<html><body><p>Asset details not found in static demo snapshot.</p></body></html>';
    const { fact, explanation: expl } = detail;
    const kk = lang === 'kk';
    const labels = data.work_order_copy[kk ? 1 : 0];
    const workshop = String(fact.workshop || '').replace(/^Workshop_/, '');
    const devRows = (fact.top_deviations || []).map((d) => {
      const unit = esc(kk && d.unit === 'м³/ч' ? 'м³/сағ' : d.unit);
      const sgn = d.delta_abs >= 0 ? '+' : '';
      const tsgn = d.trend_7d >= 0 ? '+' : '';
      return `<tr><td>${esc(kk ? d.name_kk : d.name_ru)}</td><td><b>${d.actual} ${unit}</b></td><td>${d.expected_norm} ${unit}</td><td>${sgn}${d.delta_abs} (${sgn}${d.delta_pct}%)</td><td>${tsgn}${d.trend_7d} ${unit}</td></tr>`;
    }).join('');
    const checklist = ((kk ? expl.checklist_kk : expl.checklist_ru) || [])
      .map((step) => `<li><span class="chk-box" aria-hidden="true"></span><span>${esc(step)}</span></li>`)
      .join('');

    return `<!doctype html><html lang="${esc(lang)}"><head><meta charset="utf-8"><title>${esc(labels.title)} — ${esc(fact.asset_id)} (${esc(fact.date)})</title>
<style>
  body { font: 500 13px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #111418; max-width: 860px; margin: 24px auto; padding: 0 16px; }
  h1 { font-size: 19px; border-bottom: 1px solid #111418; padding-bottom: 8px; margin: 0 0 14px; }
  h3 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #4a525d; margin: 16px 0 8px; }
  .grid { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 12px; margin: 12px 0; }
  .box { border: 1px solid #d0d5dd; border-radius: 6px; padding: 11px 13px; background: #fff; }
  table { width: 100%; border-collapse: collapse; margin: 8px 0 14px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th, td { border: 1px solid #d0d5dd; padding: 6px 9px; text-align: left; }
  th { background: #f4f5f7; font-size: 11px; text-transform: uppercase; color: #4a525d; }
  ul { list-style: none; padding: 0; margin: 8px 0 0; }
  li { display: flex; align-items: flex-start; gap: 8px; padding: 4px 0; border-bottom: 1px solid #eef1f4; }
  li:last-child { border-bottom: 0; }
  .chk-box { flex: none; width: 12px; height: 12px; margin-top: 3px; border: 1.2px solid #4a525d; border-radius: 2px; }
  .risk { color: #c23b2b; font-weight: 800; font-size: 18px; }
  @media print { .no-print { display: none; } }
</style></head><body>
<div class="no-print" style="margin-bottom:12px;">
  <button onclick="window.print()" style="padding:7px 14px;background:#0f6e66;color:#fff;border:0;border-radius:5px;font-weight:600;cursor:pointer;">${esc(labels.print)}</button>
</div>
<h1>${esc(labels.title)}</h1>
<div class="grid">
  <div class="box">
    <div><b>${esc(labels.asset)}:</b> ${esc(fact.asset_id)} (${esc(kk ? fact.asset_type_kk : fact.asset_type_ru)})</div>
    <div><b>${esc(labels.workshop)}:</b> ${esc(workshop)} · <b>${esc(labels.forecast_date)}:</b> ${esc(fact.date)}</div>
    <div><b>${esc(labels.days_since_repair)}:</b> ${fact.days_since_repair ?? '—'}</div>
  </div>
  <div class="box">
    <div><b>${esc(labels.risk)}:</b> <span class="risk">${fact.risk_7d_pct}%</span></div>
    <div><b>${esc(labels.fault)}:</b> ${esc(kk ? expl.fault_name_kk : expl.fault_name_ru)}</div>
  </div>
</div>
<div class="box" style="margin-bottom:12px;">
  <div>${esc(kk ? expl.summary_kk : expl.summary_ru)}</div>
  <div style="margin-top:6px;"><b>${esc(labels.urgency)}:</b> ${esc(kk ? expl.urgency_kk : expl.urgency_ru)}</div>
</div>
<h3>${esc(labels.readings)}</h3>
<table><thead><tr><th>${esc(labels.sensor)}</th><th>${esc(labels.actual)}</th><th>${esc(labels.expected)}</th><th>${esc(labels.deviation)}</th><th>${esc(labels.trend)}</th></tr></thead><tbody>${devRows}</tbody></table>
<div class="box"><b>${esc(labels.checklist)}</b><ul>${checklist}</ul></div>
<p style="margin-top:24px;font-size:12px;color:#6b7280;">${esc(labels.footer)}</p>
</body></html>`;
  }

  const origFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const rawUrl = typeof input === 'string' ? input : input.url;
    const url = new URL(rawUrl, window.location.origin);
    if (!url.pathname.startsWith('/api/')) {
      return origFetch(input, init);
    }
    const data = await DATA_PROMISE;
    if (url.pathname === '/api/health') return jsonResponse(data.health);
    if (url.pathname === '/api/meta') return jsonResponse(data.meta);
    if (url.pathname === '/api/overview') return jsonResponse(buildOverview(data, url.searchParams));

    if (url.pathname.startsWith('/api/asset/')) {
      const assetId = decodeURIComponent(url.pathname.slice('/api/asset/'.length));
      const reqDate = url.searchParams.get('date') || data.meta.default_date;
      const detail = data.details[`${assetId}|${reqDate}`];
      if (!detail) return jsonResponse({ detail: 'Asset not cached in static sandbox demo' }, 404);
      return jsonResponse(detail);
    }

    if (url.pathname === '/api/chat') {
      const body = JSON.parse(init?.body || '{}');
      const detail = data.details[`${body.asset_id}|${body.date}`];
      if (!detail) return jsonResponse({ detail: 'Asset not found' }, 404);
      return jsonResponse({
        ...answerStaticChat(detail, body.question, body.lang || 'ru'),
        ai_backend: data.health.ai_backend,
      });
    }

    if (url.pathname === '/api/predict_csv') {
      return jsonResponse({ detail: 'Live CSV inference requires local FastAPI backend' }, 400);
    }

    return jsonResponse({ detail: 'Unsupported static endpoint' }, 404);
  };

  const origOpen = window.open.bind(window);
  window.open = (rawUrl, target, features) => {
    if (typeof rawUrl === 'string' && rawUrl.startsWith('/api/report/')) {
      const url = new URL(rawUrl, window.location.origin);
      const assetId = decodeURIComponent(url.pathname.slice('/api/report/'.length));
      const date = url.searchParams.get('date') || '';
      const lang = url.searchParams.get('lang') === 'kk' ? 'kk' : 'ru';
      const win = origOpen('', target || '_blank', features);
      DATA_PROMISE.then((data) => {
        const html = buildWorkOrderHtml(data, assetId, date, lang);
        if (win) {
          win.document.open();
          win.document.write(html);
          win.document.close();
        }
      });
      return win;
    }
    return origOpen(rawUrl, target, features);
  };

  window.addEventListener('DOMContentLoaded', () => {
    const actions = document.querySelector('.page-actions');
    if (actions && !document.getElementById('openDeckLink')) {
      const a = document.createElement('a');
      a.id = 'openDeckLink';
      a.href = './deck/';
      a.className = 'control';
      a.style.textDecoration = 'none';
      a.innerHTML =
        '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M12 16v4m-4 0h8"/></svg>' +
        '<span>Презентация</span>';
      actions.prepend(a);
    }
    const exportBtn = document.getElementById('exportShiftBtn');
    if (exportBtn) {
      exportBtn.addEventListener('click', async (e) => {
        e.preventDefault();
        e.stopImmediatePropagation();
        const data = await DATA_PROMISE;
        const date = document.getElementById('dateSelect')?.value || data.meta.default_date;
        const ov = buildOverview(data, new URLSearchParams({ date, workshop: 'ALL', asset_type: 'ALL', top_k: '20' }));
        const cols = ['rank', 'date', 'asset_id', 'asset_type', 'workshop', 'risk_7d_pct', 'fault_type'];
        const lines = [cols.join(',')].concat(
          ov.top_assets.map((r) => cols.map((c) => JSON.stringify(r[c] ?? '')).join(','))
        );
        const blob = new Blob(['\uFEFF' + lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `leafguard_shift_${date}.csv`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 2000);
      }, true);
    }
  });
})();
"""


def export_static_site(artifacts_dir: Path, out_dir: Path, max_dates: int = 8) -> None:
    os.environ["LEAFGUARD_ARTIFACTS"] = str(artifacts_dir)
    os.environ["LEAFGUARD_DISABLE_LLM"] = "1"

    from app import backend

    backend.STATE.load()
    backend.STATE.ensure_loaded()

    health = backend.get_health()
    meta = backend.get_meta()
    all_dates: list[str] = meta["dates"]
    default_date: str = meta["default_date"]

    # Keep a clean trailing window containing default_date so size stays compact (~1.5 MB)
    if len(all_dates) > max_dates:
        idx = all_dates.index(default_date) if default_date in all_dates else len(all_dates) - 1
        start = max(0, min(len(all_dates) - max_dates, idx - max_dates + 2))
        sel_dates = all_dates[start : start + max_dates]
    else:
        sel_dates = all_dates

    meta["dates"] = sel_dates
    if default_date not in sel_dates:
        meta["default_date"] = sel_dates[-1]

    hi_thr = float(backend.STATE.cfg.get("ui", {}).get("risk_high_threshold", 0.65))
    med_thr = float(backend.STATE.cfg.get("ui", {}).get("risk_medium_threshold", 0.30))

    days_payload: dict[str, list[dict[str, Any]]] = {}
    details_payload: dict[str, dict[str, Any]] = {}

    workshops = ["ALL", *meta["workshops"]]
    asset_types = ["ALL", *meta["asset_types"]]

    for d in sel_dates:
        ov_all = backend.get_overview(date=d, workshop="ALL", asset_type="ALL", top_k=50)
        # All assets on day d for exact workshop counts & filtering
        day_df = backend.STATE.ui_df[backend.STATE.ui_df["date"] == d].copy()
        day_df = day_df.sort_values("risk_7d", ascending=False).reset_index(drop=True)

        # Build lightweight row items (all rows so filters work accurately)
        items_by_id: dict[str, dict[str, Any]] = {}
        # Pre-populate full metadata for top 30 assets of the day; lightweight stubs for remaining healthy rows
        top_set = set(day_df.head(30)["asset_id"].astype(str).tolist())
        # Also include top-10 of every workshop on default_date so every workshop click opens a dossier
        if d == meta["default_date"]:
            for ws in meta["workshops"]:
                ws_top = day_df[day_df["workshop"].astype(str) == ws].head(10)["asset_id"].astype(str).tolist()
                top_set.update(ws_top)
            for at in meta["asset_types"]:
                at_top = day_df[day_df["asset_type"].astype(str) == at].head(10)["asset_id"].astype(str).tolist()
                top_set.update(at_top)

        day_rows: list[dict[str, Any]] = []
        for rank_idx, (_, row) in enumerate(day_df.iterrows(), start=1):
            aid = str(row["asset_id"])
            risk = float(row["risk_7d"])
            sev = "critical" if risk >= hi_thr else ("elevated" if risk >= med_thr else "normal")
            ftype = str(row["display_fault_type"])
            if aid in top_set:
                fact, expl = backend._row_to_fact_and_explanation(row, prefer_llm=False)
                item = {
                    "rank": rank_idx,
                    "asset_id": fact["asset_id"],
                    "asset_type": fact["asset_type"],
                    "asset_type_ru": fact["asset_type_ru"],
                    "asset_type_kk": fact["asset_type_kk"],
                    "workshop": fact["workshop"],
                    "date": fact["date"],
                    "risk_7d": fact["risk_7d"],
                    "risk_7d_pct": fact["risk_7d_pct"],
                    "severity": sev,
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
                details_payload[f"{aid}|{d}"] = backend.get_asset_detail(
                    asset_id=aid, date=d, window=35, use_llm=False
                )
            else:
                atype = str(row["asset_type"])
                at_lbl = backend.ASSET_TYPE_LABELS.get(atype, (atype, atype))
                fm = backend.FAULT_META.get(ftype, backend.FAULT_META["healthy"])
                item = {
                    "rank": rank_idx,
                    "asset_id": aid,
                    "asset_type": atype,
                    "asset_type_ru": at_lbl[0],
                    "asset_type_kk": at_lbl[1],
                    "workshop": str(row["workshop"]),
                    "date": d,
                    "risk_7d": round(risk, 4),
                    "risk_7d_pct": round(risk * 100.0, 1),
                    "severity": sev,
                    "fault_type": ftype,
                    "fault_name_ru": fm["name_ru"],
                    "fault_name_kk": fm["name_kk"],
                }
            items_by_id[aid] = item
            day_rows.append(item)
        days_payload[d] = day_rows

    work_order_copy = [
        {k: v[0] for k, v in backend.WORK_ORDER_COPY.items()},
        {k: v[1] for k, v in backend.WORK_ORDER_COPY.items()},
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    static_out = out_dir / "static"
    if static_out.exists():
        shutil.rmtree(static_out)
    shutil.copytree(ROOT / "app" / "static", static_out)
    (static_out / "static-adapter.js").write_text(STATIC_ADAPTER_JS, encoding="utf-8")

    # Rewrite root-relative /static/ references in the static copies only
    css_path = static_out / "dashboard.css"
    css_text = css_path.read_text(encoding="utf-8")
    css_text = css_text.replace('url("/static/', 'url("./')
    css_path.write_text(css_text, encoding="utf-8")

    html_text = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    html_text = html_text.replace('href="/static/', 'href="./static/')
    html_text = html_text.replace('src="/static/', 'src="./static/')
    html_text = html_text.replace(
        '<script src="./static/i18n.js"></script>',
        '<script src="./static/static-adapter.js"></script>\n  <script src="./static/i18n.js"></script>',
    )
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    bundle = {
        "health": health,
        "meta": meta,
        "thresholds": {"critical": hi_thr, "elevated": med_thr},
        "days": days_payload,
        "details": details_payload,
        "work_order_copy": work_order_copy,
    }
    data_path = out_dir / "demo-data.json"
    data_path.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Also copy the 9-slide Executive Deck under /deck/
    deck_out = out_dir / "deck"
    (deck_out / "screenshots").mkdir(parents=True, exist_ok=True)
    (deck_out / "charts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "docs" / "LeafGuard_Executive_Deck.html", deck_out / "index.html")
    shutil.copy2(ROOT / "docs" / "LeafGuard_Executive_Deck.pptx", deck_out / "LeafGuard_Executive_Deck.pptx")
    shutil.copy2(ROOT / "docs" / "LeafGuard_Pitch_Deck.pdf", deck_out / "LeafGuard_Pitch_Deck.pdf")
    for p in (ROOT / "docs" / "screenshots").glob("*.png"):
        shutil.copy2(p, deck_out / "screenshots" / p.name)
    for p in (ROOT / "docs" / "charts").glob("*.png"):
        shutil.copy2(p, deck_out / "charts" / p.name)

    size_mb = data_path.stat().st_size / (1024 * 1024)
    print(
        f"Static site exported to {out_dir} | dates={len(sel_dates)} | "
        f"details={len(details_payload)} | demo-data.json={size_mb:.2f} MB"
    )


def build_fast_sandbox_artifacts(artifacts_dir: Path) -> None:
    """Generate synthetic sandbox data + fast 2-fold LightGBM UI bundle (~20-35s on CPU)."""
    import yaml
    from src.eda import run_eda
    from src.predict import run_predict_pipeline
    from src.synth_data import generate_synthetic_hackathon_data
    from src.train import train_pipeline
    from src.utils import load_config

    synth_data = ROOT / "data_synth"
    synth_starter = ROOT / "starter_synth"
    generate_synthetic_hackathon_data(
        out_data_dir=synth_data,
        out_starter_dir=synth_starter,
        n_train_assets=80,
        n_unseen_test_assets=20,
        n_train_days=140,
        n_test_days=45,
    )

    cfg = load_config(ROOT / "configs" / "ml_config.yaml")
    cfg["validation"]["n_temporal_folds"] = 2
    cfg["models"].update(
        {
            "use_lgbm": True,
            "use_catboost": False,
            "use_xgb": False,
            "use_temporal_nn": False,
            "use_realmlp": False,
            "use_tabpfn": False,
            "use_tri_fault_specialist": False,
            "tri_use_tabicl": False,
            "gbdt_seeds": [42],
        }
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fast_cfg_path = artifacts_dir / "sandbox_pages_cfg.yaml"
    fast_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    run_eda(synth_data, fast_cfg_path, artifacts_dir)
    train_pipeline(data_dir=synth_data, cfg_path=fast_cfg_path, artifacts_dir=artifacts_dir, fast=True)
    run_predict_pipeline(
        data_dir=synth_data,
        artifacts_dir=artifacts_dir,
        predictions_out=artifacts_dir / "predictions.csv",
        build_ui_cache=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static GitHub Pages bundle for LeafGuard AI")
    parser.add_argument("--artifacts-dir", type=Path, default=Path(".cache/gh-pages-demo"), help="Sandbox artifacts directory")
    parser.add_argument("--out-dir", type=Path, default=Path("_site"), help="Output static directory")
    parser.add_argument("--max-dates", type=int, default=8, help="Max recent dates to embed")
    parser.add_argument("--build-sandbox", action="store_true", help="Generate fast synthetic LightGBM artifacts first")
    args = parser.parse_args()
    artifacts_dir = args.artifacts_dir.resolve()
    if args.build_sandbox:
        build_fast_sandbox_artifacts(artifacts_dir)
    export_static_site(artifacts_dir, args.out_dir.resolve(), max_dates=args.max_dates)


if __name__ == "__main__":
    main()
