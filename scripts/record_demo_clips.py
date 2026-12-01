"""Automated Playwright screencast recorder for the 2:55 LeafGuard AI demo video.

Connects to an already-running LeafGuard dashboard server (default: http://127.0.0.1:8000/,
V8-GRAND UI cache), switches the UI to light theme via the sun icon in the header, and
records 8 clean 1920x1080 WebM scene clips with smooth human-like cursor motion and
exact timing / focus-box metadata (manifest.json) for Remotion assembly.

Usage:
    # 1. Start the local server in another terminal:
    #    powershell -ExecutionPolicy Bypass -File scripts/launch_demo.ps1
    # 2. Record all 8 clips:
    #    .venv\\Scripts\\python.exe scripts/record_demo_clips.py
    # Optional: re-record a subset (e.g. only chat clips):
    #    .venv\\Scripts\\python.exe scripts/record_demo_clips.py --clips 4,5
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_OUT_DIR = ROOT / "video" / "public" / "clips"
VIEWPORT = {"width": 1920, "height": 1080}

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Crisp architectural vector cursor + subtle teal click ripple (zero AI slop).
CURSOR_INIT_SCRIPT = r"""
(() => {
  if (window.__lgCursorInstalled) return;
  window.__lgCursorInstalled = true;

  let curX = 960;
  let curY = 540;

  function ensureElements() {
    if (!document.body) return null;
    let el = document.getElementById('__lg_demo_cursor');
    if (!el) {
      el = document.createElement('div');
      el.id = '__lg_demo_cursor';
      el.style.cssText = [
        'position:fixed',
        'left:0',
        'top:0',
        'width:26px',
        'height:26px',
        'pointer-events:none',
        'z-index:2147483647',
        'transform:translate3d(960px,540px,0)',
        'filter:drop-shadow(0 2px 4px rgba(9,9,11,0.32))',
        'will-change:transform',
      ].join(';');
      el.innerHTML =
        '<svg viewBox="0 0 24 24" width="24" height="24" fill="none">' +
        '<path d="M4.2 3.2L19.4 12.1L12.1 13.7L9.1 20.6L4.2 3.2Z" ' +
        'fill="#09090B" stroke="#FFFFFF" stroke-width="1.7" stroke-linejoin="round"/>' +
        '</svg>';
      document.body.appendChild(el);
    }
    return el;
  }

  window.__lgCursorMove = (x, y) => {
    curX = x;
    curY = y;
    const el = ensureElements();
    if (el) el.style.transform = `translate3d(${x}px, ${y}px, 0)`;
  };

  window.__lgCursorClick = (x, y) => {
    window.__lgCursorMove(x, y);
    if (!document.body) return;
    const ring = document.createElement('div');
    ring.style.cssText = [
      'position:fixed',
      `left:${x - 16}px`,
      `top:${y - 16}px`,
      'width:32px',
      'height:32px',
      'border-radius:999px',
      'border:2px solid #0F766E',
      'background:rgba(15,118,110,0.12)',
      'pointer-events:none',
      'z-index:2147483646',
      'transform:scale(0.45)',
      'opacity:0.95',
      'transition:transform 260ms cubic-bezier(0.16,1,0.3,1), opacity 260ms ease-out',
    ].join(';');
    document.body.appendChild(ring);
    requestAnimationFrame(() => {
      ring.style.transform = 'scale(1.45)';
      ring.style.opacity = '0';
    });
    setTimeout(() => ring.remove(), 300);
  };

  window.__lgCursorGet = () => ({ x: curX, y: curY });
  document.addEventListener('DOMContentLoaded', ensureElements);
})();
"""


def find_browser_executable(explicit: str | None) -> str | None:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Browser executable not found: {p}")
        return str(p)
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return str(cand)
    return None  # Fallback to Playwright's bundled Chromium


def verify_server(base_url: str) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected status {resp.status} from {url}")
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            f"LeafGuard server is not reachable at {base_url}. "
            "Start it first via: powershell -ExecutionPolicy Bypass -File scripts/launch_demo.ps1"
        ) from exc


def wait_dashboard_ready(page: Page, timeout_ms: int = 20_000) -> None:
    page.wait_for_selector("#detailPanel:not(.hidden)", timeout=timeout_ms)
    page.wait_for_function(
        "() => document.querySelectorAll('#top10Container .asset-row').length > 0 "
        "&& document.querySelectorAll('#devChips .deviation-tile').length >= 2 "
        "&& document.querySelectorAll('#workshopSummary .workshop-option').length >= 2",
        timeout=timeout_ms,
    )
    # Allow Plotly charts to finish initial layout pass
    page.wait_for_timeout(450)


def smooth_move_to(page: Page, target_x: float, target_y: float, duration_ms: int = 520) -> None:
    pos = page.evaluate("() => (window.__lgCursorGet ? window.__lgCursorGet() : {x:960, y:540})")
    x0, y0 = float(pos["x"]), float(pos["y"])
    steps = max(10, int(duration_ms / 16))
    # Subtle natural arc perpendicular to travel vector
    dx, dy = target_x - x0, target_y - y0
    dist = math.hypot(dx, dy)
    arc = min(28.0, dist * 0.06) * (1.0 if dx >= 0 else -1.0)
    nx = -dy / dist if dist > 1 else 0.0
    ny = dx / dist if dist > 1 else 0.0

    t_start = time.monotonic()
    for i in range(1, steps + 1):
        u = i / steps
        # Ease-in-out cubic
        e = 4 * u * u * u if u < 0.5 else 1 - pow(-2 * u + 2, 3) / 2
        bell = math.sin(math.pi * u)
        cx = x0 + dx * e + nx * arc * bell
        cy = y0 + dy * e + ny * arc * bell
        page.mouse.move(cx, cy)
        page.evaluate("([x,y]) => window.__lgCursorMove && window.__lgCursorMove(x, y)", [cx, cy])
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        target_ms = (duration_ms * i) / steps
        if target_ms > elapsed_ms:
            time.sleep((target_ms - elapsed_ms) / 1000.0)


def locator_center(loc: Locator) -> tuple[float, float]:
    box = loc.bounding_box()
    if not box:
        raise RuntimeError(f"Element has no visible bounding box: {loc}")
    return box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0


def smooth_hover(page: Page, selector: str, duration_ms: int = 500) -> tuple[float, float]:
    loc = page.locator(selector).first
    loc.wait_for(state="visible", timeout=10_000)
    cx, cy = locator_center(loc)
    smooth_move_to(page, cx, cy, duration_ms=duration_ms)
    return cx, cy


def smooth_click(
    page: Page,
    selector: str,
    *,
    move_ms: int = 520,
    pause_before_ms: int = 90,
    pause_after_ms: int = 380,
) -> tuple[float, float]:
    cx, cy = smooth_hover(page, selector, duration_ms=move_ms)
    if pause_before_ms:
        page.wait_for_timeout(pause_before_ms)
    page.evaluate("([x,y]) => window.__lgCursorClick && window.__lgCursorClick(x, y)", [cx, cy])
    page.mouse.click(cx, cy)
    if pause_after_ms:
        page.wait_for_timeout(pause_after_ms)
    return cx, cy


def smooth_scroll_to(page: Page, target_y: float, duration_ms: int = 650) -> None:
    y0 = float(page.evaluate("() => window.scrollY"))
    max_y = float(page.evaluate("() => Math.max(0, document.documentElement.scrollHeight - window.innerHeight)"))
    target = max(0.0, min(max_y, target_y))
    steps = max(12, int(duration_ms / 16))
    t_start = time.monotonic()
    for i in range(1, steps + 1):
        u = i / steps
        e = 1 - pow(1 - u, 3)  # ease-out cubic
        y = y0 + (target - y0) * e
        page.evaluate("(yy) => window.scrollTo(0, yy)", y)
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        target_ms = (duration_ms * i) / steps
        if target_ms > elapsed_ms:
            time.sleep((target_ms - elapsed_ms) / 1000.0)


def smooth_scroll_selector_into_view(page: Page, selector: str, top_offset: float = 84.0, duration_ms: int = 650) -> None:
    y_target = page.evaluate(
        """([sel, off]) => {
          const el = document.querySelector(sel);
          if (!el) return window.scrollY;
          return el.getBoundingClientRect().top + window.scrollY - off;
        }""",
        [selector, top_offset],
    )
    smooth_scroll_to(page, float(y_target), duration_ms=duration_ms)


def normalized_box(page: Page, selector: str) -> dict[str, float] | None:
    box = page.locator(selector).first.bounding_box()
    if not box:
        return None
    return {
        "x": round(box["x"] / VIEWPORT["width"], 4),
        "y": round(box["y"] / VIEWPORT["height"], 4),
        "w": round(box["width"] / VIEWPORT["width"], 4),
        "h": round(box["height"] / VIEWPORT["height"], 4),
    }


def wait_until(t0: float, target_sec: float) -> None:
    rem = target_sec - (time.monotonic() - t0)
    if rem > 0:
        time.sleep(rem)


def prepare_light_storage_state(browser: Browser, base_url: str, state_path: Path) -> None:
    """Open the dashboard, explicitly click the sun icon (#themeToggle) to enter light theme,
    and persist localStorage so all recorded clips start cleanly in light mode with zero flash."""
    ctx = browser.new_context(viewport=VIEWPORT, locale="ru-RU")
    page = ctx.new_page()
    page.goto(base_url, wait_until="networkidle")
    wait_dashboard_ready(page)
    is_dark = page.evaluate("() => document.documentElement.classList.contains('dark')")
    if is_dark:
        page.locator("#themeToggle").click()
        page.wait_for_function("() => !document.documentElement.classList.contains('dark')", timeout=5_000)
    page.locator(".lang-btn[data-lang='ru']").click()
    page.wait_for_timeout(300)
    ctx.storage_state(path=str(state_path))
    ctx.close()


def open_clip_page(
    browser: Browser,
    base_url: str,
    storage_state: Path,
    tmp_dir: Path,
) -> tuple[BrowserContext, Page, float]:
    ctx = browser.new_context(
        viewport=VIEWPORT,
        locale="ru-RU",
        storage_state=str(storage_state),
        record_video_dir=str(tmp_dir),
        record_video_size=VIEWPORT,
    )
    ctx.add_init_script(CURSOR_INIT_SCRIPT)
    page = ctx.new_page()
    t0 = time.monotonic()
    page.goto(base_url, wait_until="networkidle")
    wait_dashboard_ready(page)
    # Verify light theme is active; click sun icon if needed
    if page.evaluate("() => document.documentElement.classList.contains('dark')"):
        page.locator("#themeToggle").click()
        page.wait_for_timeout(200)
    page.evaluate("() => window.scrollTo(0, 0)")
    return ctx, page, t0


def finalize_clip(ctx: BrowserContext, page: Page, dest_path: Path) -> float:
    video = page.video
    assert video is not None, "Playwright video recording was not enabled"
    raw_path = Path(video.path())
    page.close()
    ctx.close()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        dest_path.unlink()
    shutil.move(str(raw_path), str(dest_path))
    return dest_path.stat().st_size / (1024 * 1024)


# ── CLIP 1 (0:00–0:17): Main screen, shift summary & Top-10 ────────────────────
def record_clip_01(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip01_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0
        smooth_move_to(page, 960, 140, duration_ms=300)
        wait_until(t0, clip_ready + 2.2)

        # Gentle visual tour across shift summary KPIs
        smooth_hover(page, "#kpiTotal", duration_ms=650)
        page.wait_for_timeout(900)
        smooth_hover(page, "#kpiCritical", duration_ms=550)
        page.wait_for_timeout(1100)
        smooth_hover(page, "#kpiThreat", duration_ms=650)
        page.wait_for_timeout(1200)

        # Sweep to Workshop Risk Matrix
        smooth_hover(page, "#workshopSummary", duration_ms=700)
        page.wait_for_timeout(1400)

        # Glide along Top-10 risk queue
        rows = page.locator("#top10Container .asset-row")
        for idx in range(min(4, rows.count())):
            cx, cy = locator_center(rows.nth(idx))
            smooth_move_to(page, cx, cy, duration_ms=650)
            page.wait_for_timeout(850)

        # Rest calmly on top asset dossier risk readout
        smooth_hover(page, "#detRiskPct", duration_ms=700)
        wait_until(t0, clip_ready + 18.2)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_01_overview.webm")
        return {
            "file": "clip_01_overview.webm",
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
        }


# ── CLIP 2 (0:17–0:34): Workshop tile -> All workshops -> Top asset card ───────
def record_clip_02(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip02_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0
        smooth_move_to(page, 1280, 260, duration_ms=300)
        wait_until(t0, clip_ready + 1.0)

        # Pick Workshop_4 (highest critical count) or first non-ALL workshop tile
        ws_selector = "#workshopSummary .workshop-option[data-workshop='Workshop_4']"
        if page.locator(ws_selector).count() == 0:
            ws_selector = "#workshopSummary .workshop-option:not([data-workshop='ALL'])"
        smooth_click(page, ws_selector, move_ms=650, pause_after_ms=600)
        wait_dashboard_ready(page)
        smooth_hover(page, "#top10Container .asset-row:first-child", duration_ms=600)
        page.wait_for_timeout(3100)

        # Return to "Все цехи"
        smooth_click(page, "#workshopSummary .workshop-option[data-workshop='ALL']", move_ms=650, pause_after_ms=600)
        wait_dashboard_ready(page)
        page.wait_for_timeout(1600)

        # Click top asset card in Top-10
        smooth_click(page, "#top10Container .asset-row:first-child", move_ms=650, pause_after_ms=600)
        wait_dashboard_ready(page)

        # Highlight forecast date & days since repair cleanly
        boxes = {
            "forecast_date": normalized_box(page, "#activeDatePill"),
            "date_select": normalized_box(page, "#dateSelect"),
            "repair_badge": normalized_box(page, "#detRepairBadge"),
            "dossier_header": normalized_box(page, ".dossier-header"),
        }
        smooth_hover(page, "#activeDatePill", duration_ms=600)
        page.wait_for_timeout(1700)
        smooth_hover(page, "#detRepairBadge", duration_ms=650)
        wait_until(t0, clip_ready + 18.2)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_02_filter_card.webm")
        return {
            "file": "clip_02_filter_card.webm",
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
            "focus_boxes": boxes,
        }


# ── CLIP 3 (0:34–0:59): Sensor tab -> Norm, Risk trend, SHAP, Checklist ───────
def record_clip_03(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip03_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        # Frame the dossier top (sensor tabs, sensor chart, deviation table, risk trend)
        smooth_scroll_selector_into_view(page, "#detailPanel", top_offset=72, duration_ms=600)
        page.wait_for_timeout(500)

        # Click a contrasting sensor tab first, then click the primary anomalous sensor tab (2X vibration)
        tabs = page.locator("#sensorTabs button")
        tab_count = tabs.count()
        active_idx = page.evaluate(
            "() => [...document.querySelectorAll('#sensorTabs button')].findIndex(b => b.getAttribute('aria-pressed') === 'true')"
        )
        alt_idx = 2 if active_idx != 2 and tab_count > 2 else (0 if active_idx != 0 else min(1, tab_count - 1))
        if tab_count > 1:
            cx, cy = locator_center(tabs.nth(alt_idx))
            smooth_move_to(page, cx, cy, duration_ms=550)
            page.evaluate("([x,y]) => window.__lgCursorClick && window.__lgCursorClick(x, y)", [cx, cy])
            tabs.nth(alt_idx).click()
            page.wait_for_timeout(1600)

            target_idx = max(0, int(active_idx))
            cx, cy = locator_center(tabs.nth(target_idx))
            smooth_move_to(page, cx, cy, duration_ms=550)
            page.evaluate("([x,y]) => window.__lgCursorClick && window.__lgCursorClick(x, y)", [cx, cy])
            tabs.nth(target_idx).click()
            page.wait_for_timeout(600)

        # Pause clearly over Sensor vs Norm & Deviation Table
        boxes = {
            "telemetry_split": normalized_box(page, ".telemetry-split"),
            "sensor_chart": normalized_box(page, "#sensorChart"),
            "dev_table": normalized_box(page, "#devChips"),
            "risk_trend": normalized_box(page, "#riskTrendChart"),
        }
        smooth_hover(page, "#sensorChart", duration_ms=650)
        page.wait_for_timeout(2600)
        smooth_hover(page, "#devChips .deviation-tile:first-child", duration_ms=650)
        page.wait_for_timeout(2400)
        smooth_hover(page, "#riskTrendChart", duration_ms=650)
        page.wait_for_timeout(3100)

        # Smoothly scroll down to reveal Grounded Explanation + SHAP + Checklist
        smooth_scroll_selector_into_view(page, ".diagnostics-split", top_offset=96, duration_ms=850)
        page.wait_for_timeout(600)
        boxes["shap_chart"] = normalized_box(page, "#shapChart")
        boxes["checklist"] = normalized_box(page, ".diagnostics-right")

        smooth_hover(page, "#shapChart", duration_ms=700)
        page.wait_for_timeout(3800)
        smooth_hover(page, "#checklistUl", duration_ms=700)
        wait_until(t0, clip_ready + 26.2)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_03_sensor_tabs.webm")
        return {
            "file": "clip_03_sensor_tabs.webm",
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
            "focus_boxes": boxes,
        }


# ── CLIP 4 (0:59–1:20): RU Chat query + live GGUF response + source ──────────
def record_clip_04(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    question = "Какие датчики сильнее всего отклонились от нормы?"
    with tempfile.TemporaryDirectory(prefix="lg_clip04_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        # Give bottom breathing room so the full chat answer + source sit comfortably above captions
        page.evaluate("() => { const m = document.querySelector('main.dashboard'); if (m) m.style.paddingBottom = '540px'; }")
        smooth_scroll_selector_into_view(page, ".copilot-section", top_offset=280, duration_ms=650)
        page.wait_for_timeout(600)

        # Type question visibly
        smooth_click(page, "#chatInput", move_ms=550, pause_after_ms=220)
        page.locator("#chatInput").type(question, delay=38)
        page.wait_for_timeout(350)

        # Submit and record exact timestamp
        smooth_click(page, "#chatForm button[type='submit']", move_ms=420, pause_after_ms=80)
        submit_sec = round(time.monotonic() - t0, 3)

        # Wait for local LLM answer (can take 5-20s depending on GPU cold/warm state)
        page.wait_for_function(
            "() => document.querySelector('#chatTyping')?.classList.contains('hidden') "
            "&& document.querySelectorAll('#chatLog .chat-meta').length >= 1",
            timeout=90_000,
        )
        page.evaluate("() => { const l = document.getElementById('chatLog'); if (l) l.scrollTop = l.scrollHeight; }")
        smooth_scroll_selector_into_view(page, ".copilot-section", top_offset=180, duration_ms=320)
        answer_sec = round(time.monotonic() - t0, 3)

        # Inspect source badge + full response cleanly for Remotion splice
        smooth_hover(page, "#chatLog .chat-meta", duration_ms=700)
        page.wait_for_timeout(4500)
        smooth_hover(page, "#chatLog", duration_ms=700)
        wait_until(t0, answer_sec + 14.5)
        total_sec = round(time.monotonic() - t0, 3)
        meta_text = page.locator("#chatLog .chat-meta").last.inner_text()
        mb = finalize_clip(ctx, page, out_dir / "clip_04_chat_ru.webm")
        return {
            "file": "clip_04_chat_ru.webm",
            "ready_sec": round(clip_ready, 3),
            "submit_sec": submit_sec,
            "answer_sec": answer_sec,
            "wait_sec": round(max(0.0, answer_sec - submit_sec), 3),
            "duration_sec": total_sec,
            "source_badge": meta_text,
            "size_mb": round(mb, 2),
        }


# ── CLIP 5 (1:20–1:41): Switch RU->KZ, KZ chat query, answer, return KZ->RU ──
def record_clip_05(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    question_kk = "Бригада нені тексеруі керек?"
    with tempfile.TemporaryDirectory(prefix="lg_clip05_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        smooth_move_to(page, 1480, 120, duration_ms=300)
        page.wait_for_timeout(750)

        # Switch to KZ in header
        smooth_click(page, ".lang-btn[data-lang='kk']", move_ms=600, pause_after_ms=800)

        # Give bottom breathing room so the full KZ chat answer sits cleanly above captions
        page.evaluate("() => { const m = document.querySelector('main.dashboard'); if (m) m.style.paddingBottom = '540px'; }")
        # Smooth scroll to chat section
        smooth_scroll_selector_into_view(page, ".copilot-section", top_offset=280, duration_ms=750)
        page.wait_for_timeout(450)

        # Type KZ question and send
        smooth_click(page, "#chatInput", move_ms=500, pause_after_ms=200)
        page.locator("#chatInput").type(question_kk, delay=42)
        page.wait_for_timeout(300)
        smooth_click(page, "#chatForm button[type='submit']", move_ms=400, pause_after_ms=80)
        submit_sec = round(time.monotonic() - t0, 3)

        # Wait for live KZ answer
        page.wait_for_function(
            "() => document.querySelector('#chatTyping')?.classList.contains('hidden') "
            "&& document.querySelectorAll('#chatLog .chat-meta').length >= 1",
            timeout=90_000,
        )
        page.evaluate("() => { const l = document.getElementById('chatLog'); if (l) l.scrollTop = l.scrollHeight; }")
        smooth_scroll_selector_into_view(page, ".copilot-section", top_offset=180, duration_ms=320)
        answer_sec = round(time.monotonic() - t0, 3)
        meta_text = page.locator("#chatLog .chat-meta").last.inner_text()

        # Display full KZ answer + source clearly
        smooth_hover(page, "#chatLog .chat-meta", duration_ms=700)
        page.wait_for_timeout(6800)

        # Smooth scroll back to top and return to RU
        smooth_scroll_to(page, 0, duration_ms=750)
        page.wait_for_timeout(350)
        smooth_click(page, ".lang-btn[data-lang='ru']", move_ms=580, pause_after_ms=900)
        wait_until(t0, answer_sec + 12.5)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_05_chat_kz.webm")
        return {
            "file": "clip_05_chat_kz.webm",
            "ready_sec": round(clip_ready, 3),
            "submit_sec": submit_sec,
            "answer_sec": answer_sec,
            "wait_sec": round(max(0.0, answer_sec - submit_sec), 3),
            "duration_sec": total_sec,
            "source_badge": meta_text,
            "size_mb": round(mb, 2),
        }


# ── CLIP 6 (1:41–2:01): Work order -> Print / Save PDF -> PDF preview ────────
def record_clip_06(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip06_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        # Keep work order navigation inside the same recorded tab so clip_06 is 1 seamless WebM
        page.evaluate(
            "() => { window.open = (url) => { window.location.assign(url); return window; }; }"
        )
        smooth_scroll_selector_into_view(page, "#detailPanel", top_offset=72, duration_ms=500)
        page.wait_for_timeout(1200)

        # Click "Наряд ТОиР"
        with page.expect_navigation(wait_until="networkidle", timeout=15_000):
            smooth_click(page, "#printOrderBtn", move_ms=650, pause_after_ms=120)

        page.wait_for_timeout(3200)

        # Intercept window.print() so clicking "Печать / Сохранить PDF" does not freeze headless Chrome,
        # while we ALSO render an actual A4 PDF via page.pdf() and show an authentic A4 print preview sheet!
        page.evaluate(
            """() => {
              window.__printClicked = false;
              window.print = () => { window.__printClicked = true; };
            }"""
        )

        # Click "Печать / Сохранить PDF"
        smooth_click(page, ".no-print button", move_ms=650, pause_after_ms=350)

        # Generate the real A4 PDF file on disk to prove end-to-end PDF export
        pdf_out = out_dir / "work_order_preview.pdf"
        page.pdf(path=str(pdf_out), format="A4", print_background=True, margin={"top": "12mm", "bottom": "12mm", "left": "12mm", "right": "12mm"})

        # Switch the work order page cleanly into an authentic A4 PDF Preview viewport
        page.evaluate(
            """() => {
              const titleText = document.title || 'LeafGuard_Work_Order.pdf';
              const bodyChildren = [...document.body.children].filter(el => !el.classList.contains('no-print') && el.id !== '__lg_demo_cursor');
              const paper = document.createElement('div');
              paper.id = '__lg_pdf_paper';
              paper.style.cssText = [
                'width:794px',
                'min-height:1123px',
                'margin:32px auto 48px',
                'padding:44px 48px',
                'background:#FFFFFF',
                'box-shadow:0 12px 36px rgba(0,0,0,0.34)',
                'border:1px solid #d4d4d8',
                'box-sizing:border-box',
              ].join(';');
              bodyChildren.forEach(node => paper.appendChild(node));

              const shell = document.createElement('div');
              shell.id = '__lg_pdf_shell';
              shell.style.cssText = 'min-height:100vh;background:#3f434a;padding-top:52px;padding-bottom:40px;';

              const bar = document.createElement('div');
              bar.style.cssText = [
                'position:fixed', 'top:0', 'left:0', 'right:0', 'height:52px',
                'background:#272a2f', 'color:#f4f4f5', 'display:flex',
                'align-items:center', 'justify-content:space-between',
                'padding:0 24px', 'font:600 13px/1 Manrope,sans-serif',
                'border-bottom:1px solid #3f3f46', 'z-index:1000',
              ].join(';');
              bar.innerHTML =
                '<div style="display:flex;align-items:center;gap:14px;">' +
                '<span style="padding:4px 8px;border-radius:4px;background:#0f766e;color:#fff;font-size:11px;letter-spacing:0.06em;">PDF PREVIEW</span>' +
                `<span>${titleText}</span>` +
                '</div>' +
                '<div style="display:flex;align-items:center;gap:18px;font-family:JetBrains Mono,monospace;font-size:12px;color:#a1a1aa;">' +
                '<span>A4 · 210 × 297 mm</span><span>1 / 1</span><span style="color:#14b8a6;">Сохранить как PDF</span>' +
                '</div>';

              document.body.style.cssText = 'margin:0;padding:0;max-width:none;background:#3f434a;';
              document.querySelectorAll('.no-print').forEach(el => el.remove());
              shell.appendChild(paper);
              document.body.prepend(shell);
              document.body.prepend(bar);
              window.scrollTo(0, 0);
            }"""
        )
        page.wait_for_timeout(2400)
        smooth_scroll_to(page, 260, duration_ms=1400)
        page.wait_for_timeout(3200)
        smooth_scroll_to(page, 0, duration_ms=900)
        wait_until(t0, clip_ready + 21.2)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_06_work_order.webm")
        return {
            "file": "clip_06_work_order.webm",
            "pdf_export": pdf_out.name,
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
        }


# ── CLIP 7 (2:01–2:29): Open "Метрики модели" validation modal ───────────────
def record_clip_07(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip07_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        smooth_move_to(page, 1260, 130, duration_ms=300)
        page.wait_for_timeout(900)

        # Open "Метрики модели"
        smooth_click(page, "#openMetricsBtn", move_ms=650, pause_after_ms=650)
        page.wait_for_selector("#metricsModal:not(.hidden)", timeout=8_000)
        page.wait_for_timeout(3600)

        # Smoothly scroll inside the modal dialog to display per-family table
        for step_y in (180, 360, 520):
            page.evaluate(
                "(yy) => { const d = document.getElementById('metricsModal'); if (d) d.scrollTo({top: yy, behavior: 'smooth'}); }",
                step_y,
            )
            page.wait_for_timeout(1600)

        wait_until(t0, clip_ready + 14.5)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_07_metrics.webm")
        return {
            "file": "clip_07_metrics.webm",
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
        }


# ── CLIP 8 (2:47–2:55): Return to asset card with inspection checklist ───────
def record_clip_08(browser: Browser, base_url: str, storage_state: Path, out_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lg_clip08_") as tmp:
        ctx, page, t0 = open_clip_page(browser, base_url, storage_state, Path(tmp))
        clip_ready = time.monotonic() - t0

        smooth_scroll_selector_into_view(page, ".diagnostics-split", top_offset=110, duration_ms=650)
        page.wait_for_timeout(1200)

        # Gently click first checklist step to demonstrate interactive crew sign-off
        if page.locator("#checklistUl .checklist-item").count() > 0:
            smooth_click(page, "#checklistUl .checklist-item:first-child", move_ms=650, pause_after_ms=1100)
            smooth_hover(page, "#checklistProgress", duration_ms=600)

        wait_until(t0, clip_ready + 9.5)
        total_sec = round(time.monotonic() - t0, 3)
        mb = finalize_clip(ctx, page, out_dir / "clip_08_final_checklist.webm")
        return {
            "file": "clip_08_final_checklist.webm",
            "ready_sec": round(clip_ready, 3),
            "duration_sec": total_sec,
            "size_mb": round(mb, 2),
        }


RECORDERS = {
    1: ("clip_01_overview", record_clip_01),
    2: ("clip_02_filter_card", record_clip_02),
    3: ("clip_03_sensor_tabs", record_clip_03),
    4: ("clip_04_chat_ru", record_clip_04),
    5: ("clip_05_chat_kz", record_clip_05),
    6: ("clip_06_work_order", record_clip_06),
    7: ("clip_07_metrics", record_clip_07),
    8: ("clip_08_final_checklist", record_clip_08),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record 8 Playwright demo clips for LeafGuard AI (1920x1080).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Running LeafGuard dashboard URL.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for .webm clips.")
    parser.add_argument("--clips", default="1,2,3,4,5,6,7,8", help="Comma-separated clip indices (1-8).")
    parser.add_argument("--chrome-path", default=None, help="Optional explicit path to Chrome/Chromium executable.")
    parser.add_argument("--headed", action="store_true", help="Run visible browser window instead of headless.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    clip_ids = [int(x.strip()) for x in args.clips.split(",") if x.strip()]
    for cid in clip_ids:
        if cid not in RECORDERS:
            raise ValueError(f"Unknown clip index: {cid}. Expected 1..8.")

    health = verify_server(args.base_url)
    backend_name = (health.get("ai_backend") or {}).get("backend_name", "unknown")
    print(f"[LeafGuard] Connected to {args.base_url} (AI backend: {backend_name})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    exe = find_browser_executable(args.chrome_path)
    print(f"[LeafGuard] Browser: {exe or 'Playwright bundled Chromium'} (headless={not args.headed})")

    with sync_playwright() as pw:
        launch_kwargs: dict[str, Any] = {
            "headless": not args.headed,
            "args": ["--disable-gpu-sandbox", "--no-sandbox"],
        }
        if exe:
            launch_kwargs["executable_path"] = exe
        browser = pw.chromium.launch(**launch_kwargs)
        try:
            with tempfile.TemporaryDirectory(prefix="lg_state_") as state_dir:
                state_path = Path(state_dir) / "light_ru_state.json"
                print("[LeafGuard] Switching theme to Light via sun icon (#themeToggle)...")
                prepare_light_storage_state(browser, args.base_url, state_path)

                for cid in clip_ids:
                    name, fn = RECORDERS[cid]
                    print(f"[LeafGuard] Recording {cid}/8: {name}.webm ...")
                    meta = fn(browser, args.base_url, state_path, args.out_dir)
                    manifest[name] = meta
                    print(
                        f"  -> saved {meta['file']} ({meta['duration_sec']}s, {meta['size_mb']} MB"
                        + (f", LLM wait={meta['wait_sec']}s" if "wait_sec" in meta else "")
                        + ")"
                    )
                    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                    remotion_manifest = ROOT / "video" / "src" / "data" / "recordedManifest.json"
                    if remotion_manifest.parent.exists():
                        remotion_manifest.write_text(
                            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
                        )
        finally:
            browser.close()

    print(f"[LeafGuard] Done! Clips + timing manifest saved in: {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
