import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from std_engine import (
    NIFTY_50_SYMBOLS,
    NIFTY_NEXT_50_SYMBOLS,
    format_preset_text,
    normalize_nse_symbols,
    scan_symbol_timeframe,
)

TF_OPTIONS = [
    ("3m", "3 मिनिट (3m)"),
    ("5m", "5 मिनिट (5m)"),
    ("10m", "10 मिनिट (10m)"),
    ("15m", "15 मिनिट (15m)"),
    ("30m", "अर्धा तास (30m)"),
    ("1h", "एक तास (1h)"),
    ("2h", "दोन तास (2h)"),
]
ALL_TF_KEYS = [k for k, _ in TF_OPTIONS]
COMBINED_SYMBOLS = list(dict.fromkeys(NIFTY_50_SYMBOLS + NIFTY_NEXT_50_SYMBOLS))

st.set_page_config(page_title="Demand-Supply Zone Scanner", layout="wide")
st.markdown("## Demand-Supply Zone Scanner")

PRESETS = {
    "Nifty 50 + Next 50": format_preset_text(COMBINED_SYMBOLS),
    "Nifty 50": format_preset_text(NIFTY_50_SYMBOLS),
    "Nifty Next 50": format_preset_text(NIFTY_NEXT_50_SYMBOLS),
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE",
}

preset_choice = st.radio("Select Script Type", list(PRESETS.keys()), horizontal=True)
raw_symbols = st.text_area("Symbols (comma-separated):", value=PRESETS[preset_choice], height=90)

max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=6, value=1)
max_distance_pct = st.number_input("Current price to zone entry price distance in %", 0.2, 100.0, 10.0, 0.5)

st.markdown("**Time Intervals (Checkboxes)**")
tf_cols = st.columns(4)
time_intervals = []
for idx, (tf_key, tf_label) in enumerate(TF_OPTIONS):
    with tf_cols[idx % 4]:
        if st.checkbox(tf_label, value=True, key=f"tf_chk_{tf_key}"):
            time_intervals.append(tf_key)

zone_statuses = st.multiselect(
    "Select Zone Statuses (Strict Untested Only)",
    ["Untested"],
    default=["Untested"],
)
zone_types = st.multiselect(
    "Select Zone Types (4 Patterns)",
    ["RBR", "DBR", "RBD", "DBD"],
    default=["RBR", "DBR", "RBD", "DBD"],
)
validation_types = st.multiselect(
    "Select Validation Types",
    ["TR/ATR Leg", "Boring Base", "Freshness"],
    default=["TR/ATR Leg", "Boring Base", "Freshness"],
)

scan_period_days = st.slider("Select Scan period days (पूर्ण हिस्ट्री)", min_value=5, max_value=730, value=180, step=5)
strict_impulse_filter = st.checkbox("Strict Impulse Rule (0 आल्यास बंद ठेवा)", value=False)
exclude_price_touch = st.checkbox("Current Price झोनला टच केल्यास वगळा (Pre-Touch Only)", value=True)
touch_buffer_pct = st.number_input("Touch Buffer % (0 = exact touch)", 0.0, 5.0, 0.0, 0.1)
chart_bars = st.slider("Chart Candles", min_value=12, max_value=120, value=60, step=1)
include_chart = st.checkbox("Include chart", value=True)


def zone_width_pts(sel: pd.Series) -> float:
    return round(abs(float(sel["Entry Price"]) - float(sel["Stop Loss"])), 2)


def _find_zone_idx(labels: list[str], index_obj: pd.DatetimeIndex, ts_str: str, fallback: int) -> int:
    if not ts_str or index_obj is None or len(index_obj) == 0:
        return fallback
    if ts_str in labels:
        return labels.index(ts_str)
    target = pd.to_datetime(ts_str, format="%d %b %H:%M", errors="coerce")
    if pd.isna(target):
        target = pd.to_datetime(ts_str, errors="coerce")
    if pd.isna(target):
        return fallback
    naive_idx = index_obj.tz_localize(None) if getattr(index_obj, "tz", None) is not None else index_obj
    naive_target = target.tz_localize(None) if getattr(target, "tzinfo", None) is not None else target
    return int((naive_idx - naive_target).abs().argmin())


def passes_impulse_rules(df: pd.DataFrame, row: dict, max_base: int, strict: bool = False) -> bool:
    if not strict:
        return True
    if df is None or len(df) < 4:
        return False
    base_start_str = str(row.get("Base Start", "")).strip()
    if not base_start_str:
        return False

    labels = df.index.strftime("%d %b %H:%M").tolist()
    base_idx = _find_zone_idx(labels, df.index, base_start_str, -1)
    if base_idx < 1 or base_idx >= len(df):
        return False

    leg_in = df.iloc[base_idx - 1]
    in_body = float(abs(leg_in["Close"] - leg_in["Open"]))
    in_range = float(leg_in["High"] - leg_in["Low"])
    if in_range <= 0:
        return False
    in_atr = float(leg_in["ATR"]) if "ATR" in df.columns and pd.notna(leg_in["ATR"]) else 0.0
    if in_atr > 0 and in_body < 0.8 * in_atr:
        return False

    z_type = row.get("Zone Type", "")
    leg_in_up = float(leg_in["Close"]) > float(leg_in["Open"])
    leg_out_up = z_type in {"RBR", "DBR"}
    expected_in_up = z_type in {"RBR", "RBD"}
    if leg_in_up != expected_in_up:
        return False

    for b_len in range(1, max(1, int(max_base)) + 1):
        out_idx = base_idx + b_len
        if out_idx >= len(df):
            continue
        base_slice = df.iloc[base_idx:out_idx]
        leg_out = df.iloc[out_idx]

        # २री कॅन्डल: रेंज <= 0.5 * १ल्या कॅन्डलची रेंज (बॉडी जास्त असली तरी चालेल)
        base_range_max = float((base_slice["High"] - base_slice["Low"]).max())
        boring_ok = base_range_max <= 0.5 * in_range

        # ३री कॅन्डल: १ल्या कॅन्डल एवढी किंवा त्यापेक्षा मोठी
        out_body = float(abs(leg_out["Close"] - leg_out["Open"]))
        out_range = float(leg_out["High"] - leg_out["Low"])
        out_dir_ok = (float(leg_out["Close"]) > float(leg_out["Open"])) if leg_out_up else (
            float(leg_out["Close"]) < float(leg_out["Open"])
        )
        strong_out_ok = out_dir_ok and (out_body >= in_body) and (out_range >= in_range)

        if boring_ok and strong_out_ok:
            return True
    return False


def build_zone_figure(sel: pd.Series, df_plot: pd.DataFrame, bars: int = 60, height: int = 460) -> go.Figure:
    tail = df_plot.tail(max(12, int(bars))).copy()
    labels = tail.index.strftime("%d %b %H:%M").tolist()
    n_bars = len(labels)

    default_start = max(0, n_bars - min(18, n_bars))
    x_start = _find_zone_idx(labels, tail.index, str(sel.get("Base Start", "")).strip(), default_start)
    x_end = max(x_start, _find_zone_idx(labels, tail.index, str(sel.get("Base End", "")).strip(), n_bars - 1))
    x_box_end = n_bars - 1

    entry_val = float(sel["Entry Price"])
    sl_val = float(sel["Stop Loss"])
    w_pts = zone_width_pts(sel)
    w_pct = float(sel.get("SL Risk %", 0.0))
    is_demand = sel["Zone Type"] in {"RBR", "DBR"}
    z_bot, z_top = min(entry_val, sl_val), max(entry_val, sl_val)
    zone_color = "#22c55e" if is_demand else "#ef4444"
    zone_fill = "rgba(22, 163, 74, 0.36)" if is_demand else "rgba(239, 68, 68, 0.36)"

    fig = go.Figure(
        go.Candlestick(
            x=list(range(n_bars)),
            open=tail["Open"],
            high=tail["High"],
            low=tail["Low"],
            close=tail["Close"],
            increasing_line_color="#22c55e",
            increasing_fillcolor="#22c55e",
            decreasing_line_color="#ef4444",
            decreasing_fillcolor="#ef4444",
            whiskerwidth=0.5,
            name=sel["Ticker"],
        )
    )

    if x_end >= x_start:
        fig.add_vrect(
            x0=max(0, x_start - 0.45),
            x1=min(n_bars - 1, x_end + 0.45),
            fillcolor="rgba(250, 204, 21, 0.14)",
            line_width=0,
            layer="below",
        )

    fig.add_shape(
        type="rect",
        x0=x_start,
        x1=x_box_end,
        xref="x",
        y0=z_bot,
        y1=z_top,
        yref="y",
        fillcolor=zone_fill,
        line=dict(color=zone_color, width=2),
        layer="below",
    )
    fig.add_shape(
        type="line",
        x0=x_start,
        x1=x_box_end,
        xref="x",
        y0=entry_val,
        y1=entry_val,
        yref="y",
        line=dict(color="#4ade80", width=1.8, dash="dash"),
    )
    fig.add_shape(
        type="line",
        x0=x_start,
        x1=x_box_end,
        xref="x",
        y0=sl_val,
        y1=sl_val,
        yref="y",
        line=dict(color="#f87171", width=1.8, dash="dot"),
    )

    box_mid_x = (x_start + x_box_end) / 2
    fig.add_annotation(
        x=box_mid_x,
        y=z_top,
        text=f"Entry: ₹ {entry_val:.2f}",
        showarrow=False,
        yshift=14,
        bgcolor="rgba(20, 83, 45, 0.95)",
        bordercolor="#4ade80",
        font=dict(color="#ffffff", size=11),
    )
    fig.add_annotation(
        x=box_mid_x,
        y=z_bot,
        text=f"SL: ₹ {sl_val:.2f} | w: {w_pts:.2f} ({w_pct:.2f}%)",
        showarrow=False,
        yshift=-16,
        bgcolor="rgba(127, 29, 29, 0.95)",
        bordercolor="#f87171",
        font=dict(color="#ffffff", size=11),
    )

    y_min = min(float(tail["Low"].min()), z_bot)
    y_max = max(float(tail["High"].max()), z_top)
    y_pad = max((y_max - y_min) * 0.06, 0.5)

    tick_step = max(1, n_bars // 6)
    tick_vals = list(range(0, n_bars, tick_step))
    tick_text = [labels[i] for i in tick_vals]
    short_ticker = str(sel["Ticker"]).replace("NIFTY_FIN_SERVICE", "FINNIFTY")[:14]

    fig.update_layout(
        template="plotly_dark",
        title=f"{short_ticker} ({sel['Time Frame']}) | {sel['Zone Type']} | w: {w_pts:.2f} ({w_pct:.2f}%)",
        xaxis=dict(tickmode="array", tickvals=tick_vals, ticktext=tick_text, showgrid=False),
        yaxis=dict(
            title="Price",
            range=[y_min - y_pad, y_max + y_pad],
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
        ),
        xaxis_rangeslider_visible=False,
        showlegend=False,
        height=height,
        margin=dict(l=10, r=10, t=82, b=40),
    )
    return fig


def _effective_days_for_tf(tf: str, requested_days: int) -> int:
    if tf == "3m":
        return min(requested_days, 15)
    if tf in {"5m", "10m"}:
        return min(requested_days, 45)
    if tf == "15m":
        return min(requested_days, 60)
    return requested_days


if st.button("Scan Now", type="primary"):
    if not time_intervals:
        st.warning("कृपया किमान एक Time Interval चेकबॉक्स निवडा.")
    else:
        symbols = normalize_nse_symbols(raw_symbols)
        active_tfs = [tf for tf in time_intervals if tf in ALL_TF_KEYS]
        active_types = zone_types or ["RBR", "DBR", "RBD", "DBD"]
        active_validations = list(dict.fromkeys((validation_types or []) + ["Freshness"]))
        total = max(1, len(symbols) * len(active_tfs))
        bar, done = st.progress(0), 0
        all_rows, cache = [], {}
        stats = {"raw": 0, "untested": 0, "impulse": 0, "near": 0, "errors": 0}
        last_err = ""

        for tf in active_tfs:
            tf_days = _effective_days_for_tf(tf, int(scan_period_days))
            for sym in symbols:
                try:
                    rows, df = scan_symbol_timeframe(
                        symbol=sym,
                        timeframe=tf,
                        scan_days=tf_days,
                        max_base_candles=int(max_base_candles),
                        max_distance_pct=float(max_distance_pct),
                        zone_statuses=["Untested"],
                        zone_types=active_types,
                        validation_types=active_validations,
                        exclude_price_touch=exclude_price_touch,
                        touch_buffer_pct=float(touch_buffer_pct),
                    )
                except Exception as exc:
                    stats["errors"] += 1
                    last_err = f"{sym} ({tf}): {exc}"
                    rows, df = [], None

                filtered = []
                for r in rows or []:
                    stats["raw"] += 1
                    if r.get("Test Status") != "Untested":
                        continue
                    stats["untested"] += 1
                    if r.get("Zone Type") not in active_types:
                        continue
                    if not passes_impulse_rules(df, r, int(max_base_candles), strict=strict_impulse_filter):
                        continue
                    stats["impulse"] += 1
                    dist_abs = abs(float(r.get("Zone Distance %", 0.0)))
                    if dist_abs > float(max_distance_pct):
                        continue
                    stats["near"] += 1
                    filtered.append(r)
                if filtered:
                    all_rows.extend(filtered)
                    if df is not None:
                        cache[(sym, tf)] = df
                done += 1
                bar.progress(min(done / total, 1.0))

        st.session_state["sd_rows"] = all_rows
        st.session_state["sd_cache"] = cache
        st.session_state["sd_stats"] = stats
        st.session_state["sd_last_err"] = last_err

stats = st.session_state.get("sd_stats")
if stats:
    st.caption(
        f"Debug -> Raw: {stats['raw']} | Untested: {stats['untested']} | "
        f"Impulse: {stats['impulse']} | Near Price: {stats['near']} | Err: {stats['errors']}"
    )
last_err = st.session_state.get("sd_last_err", "")
if last_err:
    st.caption(f"Last err: {last_err}")

rows = st.session_state.get("sd_rows", [])
cache = st.session_state.get("sd_cache", {})

if rows:
    out_df = pd.DataFrame(rows)
    out_df = out_df[out_df["Test Status"] == "Untested"].copy()
    out_df["_abs_dist"] = out_df["Zone Distance %"].abs()
    out_df["_parsed_date"] = pd.to_datetime(
        out_df.get("Zone Date", pd.Series("", index=out_df.index)).astype(str).str.replace(" IST", "", regex=False),
        errors="coerce",
    )
    out_df = out_df.sort_values(["_abs_dist", "_parsed_date"], ascending=[True, True], na_position="last")
    out_df["w (Pts)"] = (out_df["Entry Price"] - out_df["Stop Loss"]).abs().round(2)
    display_df = out_df.drop(columns=["Symbol", "_abs_dist", "_parsed_date"], errors="ignore")
    st.dataframe(display_df, use_container_width=True)

    if include_chart and not out_df.empty:
        pick = st.selectbox(
            "चार्ट पाहण्यासाठी Zone निवडा",
            options=list(out_df.index),
            format_func=lambda i: (
                f"{out_df.loc[i, 'Ticker']} | {out_df.loc[i, 'Time Frame']} | "
                f"{out_df.loc[i, 'Zone Type']} | dist {float(out_df.loc[i, 'Zone Distance %']):.2f}% | "
                f"w {zone_width_pts(out_df.loc[i]):.2f} | Entry {out_df.loc[i, 'Entry Price']} | SL {out_df.loc[i, 'Stop Loss']}"
            ),
        )
        sel = out_df.loc[pick]
        df_plot = cache.get((sel["Symbol"], sel["Time Frame"]))
        if df_plot is not None and not df_plot.empty:
            fig = build_zone_figure(sel, df_plot, bars=int(chart_bars), height=480)
            st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download CSV",
        display_df.to_csv(index=False).encode("utf-8"),
        "untested_zones.csv",
        "text/csv",
    )
else:
    st.caption("Scan Now दाबल्यावर फक्त Untested 4-Pattern zones येथे दिसतील.")
