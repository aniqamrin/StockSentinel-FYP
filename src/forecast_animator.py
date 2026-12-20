"""
StockSentinel — Animated T+1 Forecast Visualization Module
----------------------------------------------------------
Zero-leakage, Bloomberg-terminal-styled visualization helpers for T+1
directional AAPL price forecasts:

1. ``render_animated_forecast_stage_html(...) -> str``
   Pure inline HTML + SVG + CSS ``@keyframes`` directional motion stage that
   auto-plays inside Gradio 5 ``gr.HTML`` without ``<script>`` tags or
   external CDNs.

2. ``build_animated_tomorrow_trajectory_figure(...) -> go.Figure``
   Bloomberg-dark Plotly figure preserving the exact unscaled 60-day actual
   AAPL close trace (Trace 0) with smooth eased ``n_frames`` animation frames,
   interactive Play/Pause ``updatemenus`` buttons, and a ``T+1`` progress
   scrubber slider.
"""

from __future__ import annotations

import html
import itertools
import math
import re
import time
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


ANIMATION_SPEED_SECONDS: dict[str, float] = {
    "Slow": 2.4,
    "Normal": 1.35,
    "Fast": 0.7,
}

_FONT_STACK = "IBM Plex Mono, Consolas, 'Courier New', monospace"
_BB_BLACK = "#000000"
_BB_PLOT_BG = "#050505"
_BB_PANEL = "#0a0a0a"
_BB_GRID = "#1c1c1c"
_BB_BORDER = "#2a2a2a"
_BB_AMBER = "#ff9900"
_BB_YELLOW = "#ffd600"
_BB_GREEN = "#00e676"
_BB_RED = "#ff3333"
_BB_CYAN = "#00bfff"
_BB_WHITE = "#f2f2f2"
_BB_MUTED = "#8a8a8a"

_TOKEN_COUNTER = itertools.count(1)


def _safe_float(val: object, default: float = 0.0) -> float:
    """Return a finite float or ``default``."""
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(num):
        return float(default)
    return num


def _make_token(replay_token: Optional[str]) -> str:
    """Produce a CSS/DOM-safe alphanumeric token so every render replays."""
    if replay_token is None or str(replay_token).strip() == "":
        raw = f"{time.time_ns() % 1_000_000_000}_{next(_TOKEN_COUNTER)}"
    else:
        raw = str(replay_token)
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_")
    if not cleaned:
        cleaned = f"t{next(_TOKEN_COUNTER)}"
    if cleaned[0].isdigit():
        cleaned = f"a{cleaned}"
    return cleaned[:48]


def _extract_recent_closes(
    merged_df: Optional[pd.DataFrame],
    tail_n: int = 30,
) -> tuple[list[pd.Timestamp], list[float]]:
    """Extract up to ``tail_n`` finite historical Close observations safely."""
    if merged_df is None or not isinstance(merged_df, pd.DataFrame) or len(merged_df) == 0:
        return [], []
    if "Close" not in merged_df.columns:
        return [], []

    recent = merged_df.tail(tail_n)
    close_series = pd.to_numeric(recent["Close"], errors="coerce")
    valid_mask = close_series.notna() & np.isfinite(close_series.to_numpy(dtype=float))
    if not bool(valid_mask.any()):
        return [], []

    valid_vals = [float(v) for v in close_series[valid_mask].tolist()]
    raw_idx = recent.index[valid_mask]
    try:
        parsed_idx = pd.to_datetime(raw_idx, errors="coerce")
        if bool(parsed_idx.isna().any()):
            anchor = pd.Timestamp.utcnow().normalize()
            dates = [
                anchor - pd.offsets.BDay(len(valid_vals) - 1 - i)
                for i in range(len(valid_vals))
            ]
        else:
            dates = [pd.Timestamp(ts) for ts in parsed_idx]
    except Exception:
        anchor = pd.Timestamp.utcnow().normalize()
        dates = [
            anchor - pd.offsets.BDay(len(valid_vals) - 1 - i)
            for i in range(len(valid_vals))
        ]
    return dates, valid_vals


def _resolve_forecast_values(
    today_price: float,
    hybrid_pred: float,
    baseline_pred: float,
    fallback_close: Optional[float] = None,
    force_direction: Optional[str] = None,
) -> tuple[float, float, float, bool, Optional[str]]:
    """Sanitize anchor/forecast prices and apply optional UP/DOWN preview mirror."""
    fb = _safe_float(fallback_close, 100.0)
    if fb <= 0.0:
        fb = 100.0

    safe_today = _safe_float(today_price, fb)
    if safe_today <= 0.0:
        safe_today = fb

    safe_hyb = _safe_float(hybrid_pred, safe_today)
    if safe_hyb <= 0.0:
        safe_hyb = safe_today

    safe_base = _safe_float(baseline_pred, safe_today)
    if safe_base <= 0.0:
        safe_base = safe_today

    forced: Optional[str] = None
    if isinstance(force_direction, str):
        cand = force_direction.strip().upper()
        if cand in ("UP", "DOWN"):
            forced = cand

    if forced == "UP":
        if safe_hyb <= safe_today or abs(safe_hyb - safe_today) < safe_today * 0.002:
            delta = max(abs(safe_hyb - safe_today), safe_today * 0.015)
            safe_hyb = safe_today + delta
        if safe_base < safe_today:
            safe_base = safe_today + max(abs(safe_base - safe_today) * 0.6, safe_today * 0.006)
    elif forced == "DOWN":
        if safe_hyb >= safe_today or abs(safe_hyb - safe_today) < safe_today * 0.002:
            delta = max(abs(safe_hyb - safe_today), safe_today * 0.015)
            safe_hyb = max(0.01, safe_today - delta)
        if safe_base > safe_today:
            safe_base = max(0.01, safe_today - max(abs(safe_base - safe_today) * 0.6, safe_today * 0.006))

    is_up = safe_hyb >= safe_today
    return safe_today, safe_hyb, safe_base, is_up, forced


def _ease_out_cubic(t: float) -> float:
    t_clamped = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - t_clamped) ** 3


def _cubic_bezier_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
    y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
    return x, y


def _cubic_bezier_tangent(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    dx = 3 * u**2 * (p1[0] - p0[0]) + 6 * u * t * (p2[0] - p1[0]) + 3 * t**2 * (p3[0] - p2[0])
    dy = 3 * u**2 * (p1[1] - p0[1]) + 6 * u * t * (p2[1] - p1[1]) + 3 * t**2 * (p3[1] - p2[1])
    return dx, dy


def _estimate_bezier_length(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 48,
) -> float:
    total = 0.0
    prev = p0
    for i in range(1, steps + 1):
        curr = _cubic_bezier_point(p0, p1, p2, p3, i / steps)
        total += math.hypot(curr[0] - prev[0], curr[1] - prev[1])
        prev = curr
    return max(total, 1.0)


def _format_date_short(ts: pd.Timestamp) -> str:
    try:
        return pd.Timestamp(ts).strftime("%b %d").upper()
    except Exception:
        return "T0"


def _format_pct(delta_pct: float) -> str:
    sign = "+" if delta_pct >= 0 else ""
    return f"{sign}{delta_pct:.2f}%"


def render_animated_forecast_stage_html(
    merged_df: Optional[pd.DataFrame],
    today_price: float,
    hybrid_pred: float,
    baseline_pred: float,
    prob_up: float = 0.5,
    threshold: float = 0.50,
    speed: str = "Normal",
    replay_token: Optional[str] = None,
    force_direction: Optional[str] = None,
) -> str:
    """Render a Bloomberg-terminal pure HTML/SVG/CSS animated T+1 forecast stage.

    Uses zero ``<script>`` tags and zero external CDNs so CSS ``@keyframes``
    auto-play reliably inside Gradio 5 ``gr.HTML``. Changing ``replay_token``
    (or leaving it ``None``) regenerates unique keyframe names so every update
    replays smoothly from 0% to 100%.
    """
    tok = _make_token(replay_token)
    duration = ANIMATION_SPEED_SECONDS.get(str(speed), ANIMATION_SPEED_SECONDS["Normal"])
    safe_prob = max(0.0, min(1.0, _safe_float(prob_up, 0.5)))
    safe_thr = max(0.0, min(1.0, _safe_float(threshold, 0.50)))

    dates, closes = _extract_recent_closes(merged_df, tail_n=30)
    last_actual = closes[-1] if closes else None

    safe_today, safe_hyb, safe_base, is_up, forced = _resolve_forecast_values(
        today_price=today_price,
        hybrid_pred=hybrid_pred,
        baseline_pred=baseline_pred,
        fallback_close=last_actual,
        force_direction=force_direction,
    )

    if not closes:
        anchor_ts = pd.Timestamp.utcnow().normalize()
        dates = [anchor_ts - pd.offsets.BDay(1), anchor_ts]
        closes = [safe_today, safe_today]
    elif len(closes) == 1:
        dates = [dates[0] - pd.offsets.BDay(1), dates[0]]
        closes = [closes[0], closes[0]]

    anchor_date = dates[-1]
    next_day = anchor_date + pd.offsets.BDay(1)
    has_manual_anchor = last_actual is not None and abs(safe_today - last_actual) > 0.01

    delta_abs = safe_hyb - safe_today
    delta_pct = (delta_abs / safe_today) * 100.0 if safe_today > 0 else 0.0
    base_pct = ((safe_base - safe_today) / safe_today) * 100.0 if safe_today > 0 else 0.0
    is_flat = abs(delta_abs) < max(1e-6, safe_today * 1e-5)

    accent = _BB_GREEN if is_up else _BB_RED
    accent_soft = "rgba(0, 230, 118, 0.24)" if is_up else "rgba(255, 51, 51, 0.24)"
    accent_tint = "rgba(0, 230, 118, 0.045)" if is_up else "rgba(255, 51, 51, 0.05)"
    accent_glow = "rgba(0, 230, 118, 0.36)" if is_up else "rgba(255, 51, 51, 0.36)"
    arrow_char = "▲" if is_up else "▼"
    dir_word = "UP" if is_up else "DOWN"
    status_label = f"PREDICTED {dir_word} {arrow_char} {_format_pct(delta_pct)} → ${safe_hyb:.2f}"
    if is_flat and forced is None:
        status_label = f"PREDICTED FLAT ▲ {_format_pct(0.0)} → ${safe_hyb:.2f}"

    mode_badge = f"PREVIEW: {forced}" if forced is not None else "LIVE FORECAST"
    mode_badge_col = _BB_YELLOW if forced is not None else _BB_AMBER

    # SVG geometry (Bloomberg right-hand Y-axis)
    svg_w = 980.0
    svg_h = 264.0
    pad_l = 18.0
    pad_r = 76.0
    pad_t = 34.0
    pad_b = 34.0
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    hist_end_x = pad_l + plot_w * 0.62
    target_x = pad_l + plot_w * 0.89

    all_prices = list(closes) + [safe_today, safe_hyb, safe_base]
    p_min = min(all_prices)
    p_max = max(all_prices)
    p_span = p_max - p_min
    if p_span < max(safe_today * 0.008, 0.50):
        pad_val = max(safe_today * 0.012, 0.80)
    else:
        pad_val = p_span * 0.22
    y_lo = p_min - pad_val
    y_hi = p_max + pad_val
    y_span = max(y_hi - y_lo, 1e-4)

    def _px(price: float) -> float:
        norm = (price - y_lo) / y_span
        return pad_t + plot_h * (1.0 - norm)

    n_hist = len(closes)
    hist_points: list[tuple[float, float]] = []
    for i, c_val in enumerate(closes):
        frac = i / max(1, n_hist - 1)
        hist_points.append((pad_l + frac * (hist_end_x - pad_l), _px(c_val)))

    hist_poly = " ".join(f"{x:.2f},{y:.2f}" for x, y in hist_points)
    hist_area_d = (
        f"M {hist_points[0][0]:.2f},{pad_t + plot_h:.2f} "
        + " ".join(f"L {x:.2f},{y:.2f}" for x, y in hist_points)
        + f" L {hist_points[-1][0]:.2f},{pad_t + plot_h:.2f} Z"
    )

    anchor_pt = (hist_end_x, _px(safe_today))
    target_pt = (target_x, _px(safe_hyb))
    base_pt = (target_x, _px(safe_base))

    # Dramatic smooth cubic Bezier curve from T0 anchor to T+1 target
    dx_fc = target_pt[0] - anchor_pt[0]
    dy_fc = target_pt[1] - anchor_pt[1]
    ctrl_arch = (-0.18 * plot_h if is_up else 0.18 * plot_h) if is_flat else (0.16 * dy_fc)
    p1 = (anchor_pt[0] + dx_fc * 0.34, anchor_pt[1] + ctrl_arch)
    p2 = (anchor_pt[0] + dx_fc * 0.68, target_pt[1] - 0.12 * dy_fc)
    curve_d = (
        f"M {anchor_pt[0]:.2f},{anchor_pt[1]:.2f} "
        f"C {p1[0]:.2f},{p1[1]:.2f} {p2[0]:.2f},{p2[1]:.2f} {target_pt[0]:.2f},{target_pt[1]:.2f}"
    )
    curve_len = _estimate_bezier_length(anchor_pt, p1, p2, target_pt)

    # Ribbon fill between forecast curve and anchor horizontal level
    anchor_y = anchor_pt[1]
    ribbon_d = (
        curve_d
        + f" L {target_pt[0]:.2f},{anchor_y:.2f}"
        + f" L {anchor_pt[0]:.2f},{anchor_y:.2f} Z"
    )

    # Subtle baseline curve/line (dashed cyan)
    base_d = f"M {anchor_pt[0]:.2f},{anchor_pt[1]:.2f} L {base_pt[0]:.2f},{base_pt[1]:.2f}"
    base_len = max(math.hypot(base_pt[0] - anchor_pt[0], base_pt[1] - anchor_pt[1]), 1.0)

    # Horizontal gridlines & right-side USD ticks
    grid_parts: list[str] = []
    n_ticks = 5
    for k in range(n_ticks):
        frac = k / (n_ticks - 1)
        g_price = y_lo + frac * y_span
        gy = _px(g_price)
        grid_parts.append(
            f'<line x1="{pad_l:.1f}" y1="{gy:.2f}" x2="{svg_w - pad_r:.1f}" y2="{gy:.2f}" '
            f'stroke="{_BB_GRID}" stroke-width="1"/>'
            f'<text x="{svg_w - pad_r + 8:.1f}" y="{gy + 3.5:.2f}" fill="{_BB_MUTED}" '
            f'font-size="10" font-family="{_FONT_STACK}">${g_price:.2f}</text>'
        )

    # Subtle vertical date ticks
    mid_idx = max(0, n_hist // 2)
    v_ticks = [
        (hist_points[0][0], _format_date_short(dates[0])),
        (hist_points[mid_idx][0], _format_date_short(dates[mid_idx])),
        (hist_end_x, f"T0 ({_format_date_short(anchor_date)})"),
        (target_x, f"T+1 ({_format_date_short(next_day)})"),
    ]
    for vx, vlabel in v_ticks:
        is_key = vlabel.startswith("T0") or vlabel.startswith("T+1")
        stroke_col = "#303030" if vlabel.startswith("T0") else _BB_GRID
        dash_attr = ' stroke-dasharray="3,3"' if vlabel.startswith("T0") else ""
        lbl_col = accent if vlabel.startswith("T+1") else (_BB_AMBER if vlabel.startswith("T0") else _BB_MUTED)
        grid_parts.append(
            f'<line x1="{vx:.2f}" y1="{pad_t:.1f}" x2="{vx:.2f}" y2="{pad_t + plot_h:.1f}" '
            f'stroke="{stroke_col}" stroke-width="1"{dash_attr}/>'
            f'<text x="{vx:.2f}" y="{svg_h - 12:.1f}" text-anchor="middle" fill="{lbl_col}" '
            f'font-size="9.5" font-weight="{"700" if is_key else "400"}" '
            f'font-family="{_FONT_STACK}">{html.escape(vlabel)}</text>'
        )

    # Native SVG hover tooltip points on historical series (sample every 2nd + last)
    hist_dots: list[str] = []
    for i, ((hx, hy), dt, cv) in enumerate(zip(hist_points, dates, closes)):
        show_visible = i == n_hist - 1
        d_str = _format_date_short(dt)
        tip = html.escape(f"{d_str}: ${cv:.2f} (Actual Close)")
        if show_visible:
            hist_dots.append(
                f'<circle cx="{hx:.2f}" cy="{hy:.2f}" r="4.2" fill="{_BB_AMBER}" '
                f'stroke="{_BB_BLACK}" stroke-width="1.3"><title>{tip}</title></circle>'
            )
        else:
            hist_dots.append(
                f'<circle cx="{hx:.2f}" cy="{hy:.2f}" r="5.5" fill="transparent" '
                f'class="ss-hv-{tok}"><title>{tip}</title></circle>'
            )

    manual_anchor_svg = ""
    if has_manual_anchor:
        ax, ay = anchor_pt
        tip = html.escape(f"Manual Anchor: ${safe_today:.2f} (Last Close: ${last_actual:.2f})")
        manual_anchor_svg = (
            f'<line x1="{ax:.2f}" y1="{hist_points[-1][1]:.2f}" x2="{ax:.2f}" y2="{ay:.2f}" '
            f'stroke="{_BB_YELLOW}" stroke-width="1" stroke-dasharray="2,2" opacity="0.7"/>'
            f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="5.2" fill="{_BB_YELLOW}" '
            f'stroke="{_BB_BLACK}" stroke-width="1.2"><title>{tip}</title></circle>'
        )

    # 3 staggered directional chevrons climbing (UP) or falling (DOWN) along the curve
    chevron_parts: list[str] = []
    chevron_ts = [0.28, 0.54, 0.78]
    travel_y = -11.0 if is_up else 11.0
    for idx, ct in enumerate(chevron_ts):
        cx, cy = _cubic_bezier_point(anchor_pt, p1, p2, target_pt, ct)
        dx, dy = _cubic_bezier_tangent(anchor_pt, p1, p2, target_pt, ct)
        # Rotate chevron smoothly relative to vertical arrow orientation
        # Default triangle points UP (0 deg = (0,-1)); rotate toward curve tangent subtly
        angle_rad = math.atan2(dy, dx)
        if is_up:
            rot_deg = max(-42.0, min(42.0, (math.degrees(angle_rad) + 90.0) * 0.42))
            ch_points = "0,-6.5 6,4.5 2.4,4.5 0,0.4 -2.4,4.5 -6,4.5"
        else:
            rot_deg = max(-42.0, min(42.0, (math.degrees(angle_rad) - 90.0) * 0.42))
            ch_points = "0,6.5 6,-4.5 2.4,-4.5 0,-0.4 -2.4,-4.5 -6,-4.5"
        delay = round(duration * (0.45 + idx * 0.14), 3)
        chevron_parts.append(
            f'<g class="ss-chev-{tok}" style="animation-delay:{delay}s;">'
            f'<g transform="translate({cx:.2f}, {cy:.2f}) rotate({rot_deg:.1f})">'
            f'<polygon points="{ch_points}" fill="{accent}" stroke="{_BB_BLACK}" stroke-width="0.9">'
            f'<title>{html.escape(status_label)}</title></polygon>'
            f'</g></g>'
        )

    # Callout placement near target node (prevent clipping top/bottom/right)
    lbl_above = target_pt[1] > (pad_t + 54.0) if is_up else False
    callout_y = target_pt[1] - 26.0 if (is_up and lbl_above) else (
        target_pt[1] + 34.0 if not is_up else target_pt[1] + 32.0
    )
    callout_y = max(pad_t + 14.0, min(pad_t + plot_h - 14.0, callout_y))
    callout_x = target_pt[0] - 8.0

    # Baseline label placement (avoid colliding with hybrid target label)
    base_lbl_offset_y = 16.0 if (base_pt[1] >= target_pt[1]) else -10.0
    base_lbl_y = max(pad_t + 12.0, min(pad_t + plot_h - 8.0, base_pt[1] + base_lbl_offset_y))

    hyb_tip = html.escape(
        f"T+1 Hybrid Forecast ({_format_date_short(next_day)}): ${safe_hyb:.2f} "
        f"({_format_pct(delta_pct)}) | P(UP)={safe_prob * 100:.1f}% vs Thr {safe_thr * 100:.1f}%"
    )
    base_tip = html.escape(
        f"T+1 Baseline LSTM ({_format_date_short(next_day)}): ${safe_base:.2f} "
        f"({_format_pct(base_pct)})"
    )
    anchor_tip = html.escape(f"T0 Anchor Price: ${safe_today:.2f}")

    # Animation timing ratios
    draw_dur = round(duration, 3)
    area_delay = round(duration * 0.12, 3)
    area_dur = round(duration * 0.90, 3)
    dot_delay = round(duration * 0.78, 3)
    base_delay = round(duration * 0.18, 3)
    base_dur = round(duration * 0.75, 3)
    pulse_dur = round(max(1.25, duration * 1.15), 3)
    chev_dur = round(max(1.05, duration * 0.95), 3)

    css_text = f"""
.ss-stage-{tok} {{
  background: {_BB_BLACK};
  border: 1px solid {_BB_BORDER};
  border-top: 2px solid {accent};
  font-family: {_FONT_STACK};
  color: {_BB_WHITE};
  width: 100%;
  box-sizing: border-box;
  overflow: hidden;
}}
.ss-stage-{tok} .ss-head {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  background: {_BB_PANEL};
  border-bottom: 1px solid {_BB_GRID};
  font-size: 11px;
  letter-spacing: 0.4px;
}}
.ss-stage-{tok} .ss-title {{
  color: {_BB_AMBER};
  font-weight: 700;
}}
.ss-stage-{tok} .ss-tag {{
  display: inline-block;
  margin-left: 8px;
  padding: 1px 6px;
  border: 1px solid {mode_badge_col};
  color: {mode_badge_col};
  font-size: 9.5px;
  font-weight: 600;
}}
.ss-stage-{tok} .ss-pill {{
  padding: 2px 8px;
  border: 1px solid {accent};
  background: {accent_tint};
  color: {accent};
  font-weight: 700;
  font-size: 11px;
  opacity: 0;
  animation: ss-badge-{tok} 0.45s cubic-bezier(0.22, 1, 0.36, 1) {round(duration * 0.35, 3)}s forwards;
}}
.ss-stage-{tok} .ss-svg-wrap {{
  width: 100%;
  background: {_BB_BLACK};
  line-height: 0;
}}
.ss-stage-{tok} .ss-foot {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 5px 10px;
  background: {_BB_PANEL};
  border-top: 1px solid {_BB_GRID};
  font-size: 10px;
  color: {_BB_MUTED};
}}
.ss-stage-{tok} .ss-leg-item {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-right: 12px;
}}
.ss-stage-{tok} .ss-swatch {{
  display: inline-block;
  width: 9px;
  height: 3px;
}}
.ss-curve-{tok} {{
  stroke-dasharray: {curve_len:.2f};
  stroke-dashoffset: {curve_len:.2f};
  animation: ss-draw-{tok} {draw_dur}s cubic-bezier(0.22, 1, 0.36, 1) 0.04s forwards;
}}
.ss-base-{tok} {{
  stroke-dasharray: 5,4;
  opacity: 0;
  animation: ss-base-{tok} {base_dur}s ease-out {base_delay}s forwards;
}}
.ss-clip-rect-{tok} {{
  animation: ss-sweep-{tok} {area_dur}s cubic-bezier(0.22, 1, 0.36, 1) {area_delay}s forwards;
}}
.ss-target-{tok} {{
  opacity: 0;
  transform-box: fill-box;
  transform-origin: center;
  animation: ss-pop-{tok} 0.38s cubic-bezier(0.22, 1, 0.36, 1) {dot_delay}s forwards;
}}
.ss-radar-a-{tok}, .ss-radar-b-{tok} {{
  opacity: 0;
  transform-box: fill-box;
  transform-origin: center;
  animation: ss-pulse-{tok} {pulse_dur}s ease-out {dot_delay}s infinite;
}}
.ss-radar-b-{tok} {{
  animation-delay: {round(dot_delay + pulse_dur * 0.45, 3)}s;
}}
.ss-chev-{tok} {{
  opacity: 0;
  animation: ss-chev-{tok} {chev_dur}s ease-in-out infinite;
}}
.ss-hv-{tok}:hover {{
  fill: rgba(255, 153, 0, 0.35);
}}
.ss-callout-{tok} {{
  opacity: 0;
  animation: ss-badge-{tok} 0.4s ease-out {round(duration * 0.72, 3)}s forwards;
}}
@keyframes ss-draw-{tok} {{
  from {{ stroke-dashoffset: {curve_len:.2f}; }}
  to {{ stroke-dashoffset: 0; }}
}}
@keyframes ss-base-{tok} {{
  from {{ opacity: 0; }}
  to {{ opacity: 0.92; }}
}}
@keyframes ss-sweep-{tok} {{
  from {{ width: 0px; }}
  to {{ width: {max(dx_fc + 16.0, 20.0):.2f}px; }}
}}
@keyframes ss-pop-{tok} {{
  0% {{ opacity: 0; transform: scale(0.35); }}
  70% {{ opacity: 1; transform: scale(1.18); }}
  100% {{ opacity: 1; transform: scale(1); }}
}}
@keyframes ss-pulse-{tok} {{
  0% {{ opacity: 0.78; transform: scale(0.65); }}
  100% {{ opacity: 0; transform: scale(2.85); }}
}}
@keyframes ss-chev-{tok} {{
  0% {{ opacity: 0; transform: translateY({-travel_y * 0.65:.2f}px); }}
  28% {{ opacity: 0.95; transform: translateY(0px); }}
  72% {{ opacity: 0.92; transform: translateY({travel_y:.2f}px); }}
  100% {{ opacity: 0; transform: translateY({travel_y * 1.35:.2f}px); }}
}}
@keyframes ss-badge-{tok} {{
  from {{ opacity: 0; transform: translateY(4px); }}
  to {{ opacity: 1; transform: translateY(0px); }}
}}
@media (prefers-reduced-motion: reduce) {{
  .ss-curve-{tok},
  .ss-base-{tok},
  .ss-clip-rect-{tok},
  .ss-target-{tok},
  .ss-chev-{tok},
  .ss-callout-{tok},
  .ss-stage-{tok} .ss-pill {{
    animation: none !important;
    opacity: 1 !important;
    transform: none !important;
  }}
  .ss-curve-{tok} {{
    stroke-dashoffset: 0 !important;
  }}
  .ss-clip-rect-{tok} {{
    width: {max(dx_fc + 16.0, 20.0):.2f}px !important;
  }}
  .ss-radar-a-{tok}, .ss-radar-b-{tok} {{
    animation: none !important;
    opacity: 0 !important;
  }}
}}
"""

    grad_y1 = "100%" if is_up else "0%"
    grad_y2 = "0%" if is_up else "100%"

    zone_w = max(0.0, (svg_w - pad_r) - hist_end_x)
    stage_html = (
        f'<div id="ss-stage-{tok}" class="ss-stage-{tok}">'
        f"<style>{css_text}</style>"
        f'<div class="ss-head">'
        f'<div><span class="ss-title">AAPL US EQUITY &middot; T+1 DIRECTIONAL MOTION STAGE</span>'
        f'<span class="ss-tag">{html.escape(mode_badge)}</span></div>'
        f'<div class="ss-pill">{html.escape(status_label)}</div>'
        f"</div>"
        f'<div class="ss-svg-wrap">'
        f'<svg viewBox="0 0 {int(svg_w)} {int(svg_h)}" width="100%" height="250" '
        f'role="img" aria-label="{html.escape(status_label)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f"<defs>"
        f'<linearGradient id="ss-hist-grad-{tok}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{_BB_AMBER}" stop-opacity="0.16"/>'
        f'<stop offset="100%" stop-color="{_BB_AMBER}" stop-opacity="0.0"/>'
        f"</linearGradient>"
        f'<linearGradient id="ss-fc-grad-{tok}" x1="0" y1="{grad_y1}" x2="0" y2="{grad_y2}">'
        f'<stop offset="0%" stop-color="{accent}" stop-opacity="0.03"/>'
        f'<stop offset="100%" stop-color="{accent}" stop-opacity="0.30"/>'
        f"</linearGradient>"
        f'<clipPath id="ss-sweep-clip-{tok}">'
        f'<rect class="ss-clip-rect-{tok}" x="{anchor_pt[0]:.2f}" y="{pad_t - 10:.2f}" '
        f'width="0" height="{plot_h + 20:.2f}"/>'
        f"</clipPath>"
        f"</defs>"
        # Forecast horizon tinted panel
        f'<rect x="{hist_end_x:.2f}" y="{pad_t:.1f}" width="{zone_w:.2f}" height="{plot_h:.1f}" '
        f'fill="{accent_tint}"/>'
        f'<text x="{pad_l + 6:.1f}" y="{pad_t - 11:.1f}" fill="{_BB_MUTED}" font-size="9.5" '
        f'font-family="{_FONT_STACK}">ACTUAL 30D CLOSE (USD)</text>'
        f'<text x="{hist_end_x + 8:.2f}" y="{pad_t - 11:.1f}" fill="{accent}" font-size="9.5" '
        f'font-weight="700" font-family="{_FONT_STACK}">T+1 PROJECTION HORIZON ({arrow_char} {dir_word})</text>'
        # Gridlines & axis labels
        + "".join(grid_parts)
        # Anchor horizontal reference line
        + f'<line x1="{hist_end_x:.2f}" y1="{anchor_y:.2f}" x2="{svg_w - pad_r:.1f}" y2="{anchor_y:.2f}" '
        f'stroke="#3a3a3a" stroke-width="1" stroke-dasharray="2,3"/>'
        # Historical 30D area + line
        f'<path d="{hist_area_d}" fill="url(#ss-hist-grad-{tok})"/>'
        f'<polyline fill="none" stroke="{_BB_AMBER}" stroke-width="2.0" '
        f'stroke-linejoin="round" stroke-linecap="round" points="{hist_poly}"/>'
        + "".join(hist_dots)
        + manual_anchor_svg
        # Animated ribbon area underneath/above forecast curve
        + f'<path d="{ribbon_d}" fill="url(#ss-fc-grad-{tok})" clip-path="url(#ss-sweep-clip-{tok})"/>'
        # Baseline dashed cyan reference line + dot
        + f'<path class="ss-base-{tok}" d="{base_d}" fill="none" stroke="{_BB_CYAN}" stroke-width="1.6"/>'
        f'<g class="ss-base-{tok}">'
        f'<rect x="{base_pt[0] - 4:.2f}" y="{base_pt[1] - 4:.2f}" width="8" height="8" '
        f'transform="rotate(45 {base_pt[0]:.2f} {base_pt[1]:.2f})" fill="{_BB_CYAN}" '
        f'stroke="{_BB_BLACK}" stroke-width="1"><title>{base_tip}</title></rect>'
        f'<text x="{base_pt[0]:.2f}" y="{base_lbl_y:.2f}" text-anchor="middle" '
        f'fill="{_BB_CYAN}" font-size="9.5" font-weight="600" '
        f'font-family="{_FONT_STACK}">BAS ${safe_base:.2f}</text>'
        f"</g>"
        # Glow halo stroke + crisp animated forecast curve
        + f'<path class="ss-curve-{tok}" d="{curve_d}" fill="none" stroke="{accent_glow}" '
        f'stroke-width="7.5" stroke-linecap="round"/>'
        f'<path class="ss-curve-{tok}" d="{curve_d}" fill="none" stroke="{accent}" '
        f'stroke-width="3.0" stroke-linecap="round">'
        f"<title>{hyb_tip}</title></path>"
        # Anchor dot at T0
        + f'<circle cx="{anchor_pt[0]:.2f}" cy="{anchor_pt[1]:.2f}" r="4.5" '
        f'fill="{_BB_AMBER}" stroke="{_BB_BLACK}" stroke-width="1.4">'
        f"<title>{anchor_tip}</title></circle>"
        # Animated chevrons climbing / falling along forecast curve
        + "".join(chevron_parts)
        # Pulsing radar halo around T+1 target node
        + f'<circle class="ss-radar-a-{tok}" cx="{target_pt[0]:.2f}" cy="{target_pt[1]:.2f}" r="9" '
        f'fill="none" stroke="{accent}" stroke-width="2.0"/>'
        f'<circle class="ss-radar-b-{tok}" cx="{target_pt[0]:.2f}" cy="{target_pt[1]:.2f}" r="9" '
        f'fill="{accent_soft}" stroke="{accent}" stroke-width="1.2"/>'
        f'<circle class="ss-target-{tok}" cx="{target_pt[0]:.2f}" cy="{target_pt[1]:.2f}" r="6.2" '
        f'fill="{accent}" stroke="{_BB_BLACK}" stroke-width="1.6">'
        f"<title>{hyb_tip}</title></circle>"
        # Target callout label
        + f'<g class="ss-callout-{tok}">'
        f'<text x="{callout_x:.2f}" y="{callout_y:.2f}" text-anchor="end" '
        f'fill="{accent}" font-size="11.5" font-weight="700" '
        f'font-family="{_FONT_STACK}">{html.escape(status_label)}</text>'
        f"</g>"
        f"</svg>"
        f"</div>"
        f'<div class="ss-foot">'
        f'<div>'
        f'<span class="ss-leg-item"><span class="ss-swatch" style="background:{_BB_AMBER};"></span>30D ACTUAL</span>'
        f'<span class="ss-leg-item"><span class="ss-swatch" style="background:{accent};"></span>T+1 HYBRID ({arrow_char})</span>'
        f'<span class="ss-leg-item"><span class="ss-swatch" style="background:{_BB_CYAN};"></span>T+1 BASELINE</span>'
        f'</div>'
        f'<div>P(UP): <strong style="color:{accent};">{safe_prob * 100:.1f}%</strong> '
        f'&middot; THR: {safe_thr * 100:.1f}% &middot; SPEED: {duration:.2f}s</div>'
        f"</div>"
        f"</div>"
    )
    return stage_html


def build_animated_tomorrow_trajectory_figure(
    merged_df: Optional[pd.DataFrame],
    today_price: float,
    hybrid_pred: float,
    baseline_pred: float,
    n_frames: int = 20,
) -> go.Figure:
    """Build an animated Bloomberg-dark Plotly T+1 trajectory figure.

    Critical invariant:
      Trace 0 is always named ``"60D AAPL CLOSE (ACTUAL)"`` and holds the exact
      unscaled ``merged_df["Close"].tail(60)`` values even when ``today_price``
      differs from the latest historical close.
    """
    frame_count = max(2, int(n_frames))
    dates, closes = _extract_recent_closes(merged_df, tail_n=60)
    last_actual_close = closes[-1] if closes else None

    safe_today, safe_hyb, safe_base, is_up, _ = _resolve_forecast_values(
        today_price=today_price,
        hybrid_pred=hybrid_pred,
        baseline_pred=baseline_pred,
        fallback_close=last_actual_close,
        force_direction=None,
    )

    if not closes:
        anchor_date = pd.Timestamp.utcnow().normalize()
        dates = [anchor_date]
        closes = [safe_today]
        last_actual_close = safe_today
    else:
        anchor_date = dates[-1]

    next_day = anchor_date + pd.offsets.BDay(1)
    hyb_col = _BB_GREEN if is_up else _BB_RED
    hyb_fill = "rgba(0,230,118,0.18)" if is_up else "rgba(255,51,51,0.18)"
    arrow_symbol = "triangle-up" if is_up else "triangle-down"
    delta_pct = ((safe_hyb - safe_today) / safe_today) * 100.0 if safe_today > 0 else 0.0
    dir_word = "UP" if is_up else "DOWN"
    arrow_char = "▲" if is_up else "▼"
    play_label = f"▶ ANIMATE {dir_word}"

    has_manual_anchor = (
        last_actual_close is not None and abs(safe_today - last_actual_close) > 0.01
    )

    # Interpolate timestamps smoothly between anchor_date and next_day
    anchor_ns = pd.Timestamp(anchor_date).value
    next_ns = pd.Timestamp(next_day).value
    span_ns = max(1, next_ns - anchor_ns)

    def _interp_path(progress: float, samples: int = 16) -> tuple[list[pd.Timestamp], list[float], list[float], list[float]]:
        p_end = max(0.0, min(1.0, progress))
        if p_end <= 0.0:
            ts = [pd.Timestamp(anchor_date)]
            ys = [safe_today]
            y_anchor = [safe_today]
            y_base = [safe_today]
            return ts, ys, y_anchor, y_base

        n_pts = max(2, int(round(samples * p_end)) + 1)
        ts_list: list[pd.Timestamp] = []
        ys_list: list[float] = []
        ya_list: list[float] = []
        yb_list: list[float] = []
        dy = safe_hyb - safe_today
        for k in range(n_pts):
            u = (k / (n_pts - 1)) * p_end
            eased = _ease_out_cubic(u)
            t_val = pd.Timestamp(int(round(anchor_ns + span_ns * u)))
            # Smooth slight S-bend curve ending exactly at hybrid_pred at u=1
            ts_list.append(t_val)
            ys_list.append(safe_today + dy * eased)
            ya_list.append(safe_today)
            yb_list.append(safe_today + (safe_base - safe_today) * u)
        return ts_list, ys_list, ya_list, yb_list

    fig = go.Figure()

    # Trace 0: exact unscaled 60D historical close series (CRITICAL INVARIANT)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            name="60D AAPL CLOSE (ACTUAL)",
            mode="lines",
            line=dict(color=_BB_AMBER, width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Actual Close: $%{y:.2f}<extra></extra>",
        )
    )

    if has_manual_anchor:
        fig.add_trace(
            go.Scatter(
                x=[anchor_date],
                y=[safe_today],
                name=f"MANUAL ANCHOR (${safe_today:.2f})",
                mode="markers+text",
                marker=dict(
                    size=10,
                    symbol="star",
                    color=_BB_YELLOW,
                    line=dict(color=_BB_BLACK, width=1),
                ),
                text=[f" ANCHOR ${safe_today:.2f}"],
                textposition="top left",
                textfont=dict(color=_BB_YELLOW, size=10, family=_FONT_STACK),
                hovertemplate="Manual Anchor: $%{y:.2f}<extra></extra>",
            )
        )

    dyn_start = len(fig.data)
    dyn_indices = [dyn_start, dyn_start + 1, dyn_start + 2, dyn_start + 3]

    end_ts, end_hyb, end_anchor, end_base = _interp_path(1.0)

    # Dynamic Trace A: hidden anchor baseline for clean tonexty ribbon fill
    fig.add_trace(
        go.Scatter(
            x=end_ts,
            y=end_anchor,
            name="ANCHOR REF",
            mode="lines",
            line=dict(color="rgba(0,0,0,0)", width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Dynamic Trace B: Hybrid projection curved path + glowing ribbon area fill
    fig.add_trace(
        go.Scatter(
            x=end_ts,
            y=end_hyb,
            name="T+1 HYBRID LSTM+FINBERT",
            mode="lines",
            line=dict(color=hyb_col, width=2.8),
            fill="tonexty",
            fillcolor=hyb_fill,
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Hybrid: $%{y:.2f}<extra></extra>",
        )
    )

    # Dynamic Trace C: Moving directional arrowhead marker
    fig.add_trace(
        go.Scatter(
            x=[end_ts[-1]],
            y=[end_hyb[-1]],
            name=f"T+1 TARGET ({arrow_char} {dir_word})",
            mode="markers+text",
            marker=dict(
                size=13,
                symbol=arrow_symbol,
                color=hyb_col,
                line=dict(color=_BB_BLACK, width=1.2),
            ),
            text=[f" HYB ${safe_hyb:.2f} ({_format_pct(delta_pct)})"],
            textposition="middle right",
            textfont=dict(color=hyb_col, size=10.5, family=_FONT_STACK),
            hovertemplate=(
                f"Hybrid T+1 ({dir_word} {arrow_char}): "
                "$%{y:.2f}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Dynamic Trace D: Dashed cyan Baseline LSTM reference
    fig.add_trace(
        go.Scatter(
            x=end_ts,
            y=end_base,
            name="T+1 BASELINE LSTM",
            mode="lines+markers+text",
            line=dict(color=_BB_CYAN, width=1.8, dash="dot"),
            marker=dict(size=7, symbol="diamond", color=_BB_CYAN),
            text=[""] * (len(end_ts) - 1) + [f" BAS ${safe_base:.2f}"],
            textposition="bottom right",
            textfont=dict(color=_BB_CYAN, size=10, family=_FONT_STACK),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Baseline: $%{y:.2f}<extra></extra>",
        )
    )

    # Build n_frames smooth eased Plotly animation frames
    frames: list[go.Frame] = []
    slider_steps: list[dict] = []
    for idx in range(frame_count):
        progress = idx / (frame_count - 1)
        pct_int = int(round(progress * 100))
        frame_name = f"{pct_int}%"
        f_ts, f_hyb, f_anchor, f_base = _interp_path(progress)
        tip_val = f_hyb[-1]
        tip_pct = ((tip_val - safe_today) / safe_today) * 100.0 if safe_today > 0 else 0.0
        tip_lbl = f" HYB ${tip_val:.2f} ({_format_pct(tip_pct)})"
        base_lbl = f" BAS ${f_base[-1]:.2f}" if idx == frame_count - 1 else ""

        frames.append(
            go.Frame(
                name=frame_name,
                traces=dyn_indices,
                data=[
                    go.Scatter(x=f_ts, y=f_anchor),
                    go.Scatter(x=f_ts, y=f_hyb, fill="tonexty", fillcolor=hyb_fill),
                    go.Scatter(
                        x=[f_ts[-1]],
                        y=[tip_val],
                        text=[tip_lbl],
                        marker=dict(
                            size=11 + 3 * math.sin(progress * math.pi),
                            symbol=arrow_symbol,
                            color=hyb_col,
                            line=dict(color=_BB_BLACK, width=1.2),
                        ),
                    ),
                    go.Scatter(
                        x=f_ts,
                        y=f_base,
                        text=[""] * (len(f_ts) - 1) + [base_lbl],
                    ),
                ],
            )
        )
        slider_steps.append(
            {
                "label": frame_name,
                "method": "animate",
                "args": [
                    [frame_name],
                    {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": True},
                        "transition": {"duration": 0},
                    },
                ],
            }
        )

    fig.frames = frames

    # Stable axis bounds so the plot never jumps during playback
    all_y = list(closes) + [safe_today, safe_hyb, safe_base]
    y_min = min(all_y)
    y_max = max(all_y)
    y_pad = max((y_max - y_min) * 0.14, safe_today * 0.008, 0.50)

    x_left = pd.Timestamp(dates[0]) - pd.Timedelta(days=1)
    x_right = pd.Timestamp(next_day) + pd.offsets.BDay(11)

    d0 = pd.Timestamp(dates[0]).strftime("%Y-%m-%d")
    d1 = pd.Timestamp(anchor_date).strftime("%Y-%m-%d")
    title_text = f"<b>AAPL US EQUITY — ACTUAL 60D ({d0} → {d1}) &amp; T+1 PROJECTION</b>"

    fig.update_layout(
        title=dict(
            text=title_text,
            font=dict(size=12.5, color=_BB_AMBER, family=_FONT_STACK),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=_BB_BLACK,
        plot_bgcolor=_BB_PLOT_BG,
        font=dict(color="#e5e5e5", family=_FONT_STACK, size=11),
        height=330,
        margin=dict(l=16, r=70, t=54, b=58),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor=_BB_PANEL,
            bordercolor="#2e2e2e",
            borderwidth=1,
            font=dict(size=10, color=_BB_YELLOW),
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=_BB_PANEL,
            bordercolor=_BB_AMBER,
            font=dict(family=_FONT_STACK, size=11, color="#ffffff"),
        ),
        xaxis=dict(
            range=[x_left, x_right],
            gridcolor=_BB_GRID,
            linecolor="#2e2e2e",
            zerolinecolor=_BB_GRID,
            tickfont=dict(color=_BB_MUTED, size=10, family=_FONT_STACK),
        ),
        yaxis=dict(
            side="right",
            range=[y_min - y_pad, y_max + y_pad],
            tickprefix="$",
            gridcolor=_BB_GRID,
            linecolor="#2e2e2e",
            zerolinecolor=_BB_GRID,
            tickfont=dict(color="#d8d8d8", size=10, family=_FONT_STACK),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.01,
                y=-0.16,
                xanchor="left",
                yanchor="top",
                bgcolor="#121212",
                bordercolor=hyb_col,
                borderwidth=1,
                font=dict(color=hyb_col, size=10, family=_FONT_STACK),
                pad=dict(r=6, t=2),
                showactive=False,
                buttons=[
                    dict(
                        label=play_label,
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 55, "redraw": True},
                                "fromcurrent": False,
                                "transition": {"duration": 20, "easing": "cubic-in-out"},
                            },
                        ],
                    ),
                    dict(
                        label="⏸ PAUSE",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=frame_count - 1,
                currentvalue=dict(
                    prefix="T+1: ",
                    font=dict(color=_BB_AMBER, size=10, family=_FONT_STACK),
                    xanchor="right",
                    visible=True,
                ),
                transition=dict(duration=0),
                pad=dict(t=8, b=4),
                len=0.72,
                x=0.26,
                y=-0.12,
                bgcolor="#111111",
                bordercolor="#2e2e2e",
                borderwidth=1,
                tickcolor=_BB_MUTED,
                font=dict(color=_BB_MUTED, size=9, family=_FONT_STACK),
                steps=slider_steps,
            )
        ],
    )
    return fig
