import os
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from std_engine import (
    NIFTY_50_SYMBOLS,
    NIFTY_NEXT_50_SYMBOLS,
    format_preset_text,
    normalize_nse_symbols,
    scan_symbol_timeframe,
)

st.set_page_config(page_title="Demand-Supply Zone Scanner", layout="wide")
st.markdown("## Demand-Supply Zone Scanner")

PRESETS = {
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE",
    "Nifty 50": format_preset_text(NIFTY_50_SYMBOLS),
    "Nifty Next 50": format_preset_text(NIFTY_NEXT_50_SYMBOLS),
    "Nifty 50 + Next 50": format_preset_text(NIFTY_50_SYMBOLS + NIFTY_NEXT_50_SYMBOLS),
}

preset_choice = st.radio("Select Script Type", list(PRESETS.keys()), horizontal=True)
raw_symbols = st.text_area("Symbols (comma-separated):", value=PRESETS[preset_choice], height=80)

max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=6, value=3)
max_distance_pct = st.number_input("Current price to zone entry price distance in %", 0.2, 100.0, 10.0, 0.5)

time_intervals = st.multiselect(
    "Select Time Intervals",
    ["3m", "5m", "10m", "15m", "30m", "1h", "2h"],
    default=["15m"],
)
zone_statuses = st.multiselect(
    "Select Zone Statuses (Strict Untested Only)",
    ["Untested"],
    default=["Untested"],
)
zone_types = st.multiselect(
    "Select Zone Types",
    ["RBR", "DBR", "RBD", "DBD"],
    default=["RBR", "DBR", "RBD", "DBD"],
)
validation_types = st.multiselect(
    "Select Validation Types",
    ["TR/ATR Leg", "Boring Base", "Freshness"],
    default=["TR/ATR Leg", "Boring Base", "Freshness"],
)

scan_period_days = st.slider("Select Scan period days", min_value=5, max_value=730, value=60, step=5)
exclude_price_touch = st.checkbox("Current Price झोनला टच केल्यास वगळा (Pre-Touch Only)", value=True)
touch_buffer_pct = st.number_input("Touch Buffer % (0 = exact touch)", 0.0, 5.0, 0.0, 0.1)
chart_bars = st.slider("Chart Candles", min_value=12, max_value=120, value=60, step=1)
include_chart = st.checkbox("Include chart", value=True)
show_post_charts = st.checkbox("Post Charts (Top Zones Gallery + Telegram Post)", value=True)
post_limit = st.slider("Post Charts संख्या", min_value=1, max_value=12, value=4)


def zone_width_pts(sel: pd.Series) -> float:
    return round(abs(float(sel["Entry Price"]) - float(sel["Stop Loss"])), 2)


def _find_zone_idx(labels: list[str], index_obj: pd.DatetimeIndex, ts_str: str, fallback: int) -> int:
    if not ts_str:
        return fallback
    if ts_str in labels:
        return labels.index(ts_str)
    target = pd.to_datetime(ts_str, format="%d %b %H:%M", errors="coerce")
    if pd.isna(target):
        return fallback
    naive_idx = index_obj.tz_localize(None) if index_obj.tz is not None else index_obj
    return int((naive_idx - target).abs().argmin())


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


def post_zone_to_telegram(sel: pd.Series, fig: go.Figure) -> tuple[bool, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN किंवा TELEGRAM_CHAT_ID सेट नाही."

    w_pts = zone_width_pts(sel)
    caption = (
        f"Untested Zone Post: {sel['Ticker']} | {sel['Time Frame']} | {sel['Zone Type']}\n"
        f"Close: ₹{sel['Close Price']} | Entry: ₹{sel['Entry Price']} | SL: ₹{sel['Stop Loss']} | w: {w_pts:.2f} ({sel['SL Risk %']}%)"
    )
    try:
        png_bytes = fig.to_image(format="png", width=1000, height=560, scale=1.5)
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": caption},
            files={"photo": ("zone_chart.png", png_bytes, "image/png")},
            timeout=25,
        )
        return resp.ok, "Telegram वर फोटो पोस्ट झाला." if resp.ok else f"Photo error: {resp.status_code}"
    except Exception:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": caption},
            timeout=20,
        )
        return resp.ok, "Telegram वर मेसेज पोस्ट झाला (kaleido नसल्याने text post)." if resp.ok else "Post failed."


if st.button("Scan Now", type="primary"):
    symbols = normalize_nse_symbols(raw_symbols)
    active_tfs = time_intervals or ["15m"]
    active_validations = list(dict.fromkeys((validation_types or []) + ["Freshness"]))
    total = max(1, len(symbols) * len(active_tfs))
    bar, done = st.progress(0), 0
    all_rows, cache = [], {}

    for tf in active_tfs:
        for sym in symbols:
            rows, df = scan_symbol_timeframe(
                symbol=sym,
                timeframe=tf,
                scan_days=int(scan_period_days),
                max_base_candles=int(max_base_candles),
                max_distance_pct=float(max_distance_pct),
                zone_statuses=["Untested"],
                zone_types=zone_types,
                validation_types=active_validations,
                exclude_price_touch=exclude_price_touch,
                touch_buffer_pct=float(touch_buffer_pct),
            )
            untested_rows = [r for r in rows if r.get("Test Status") == "Untested"]
            if untested_rows:
                all_rows.extend(untested_rows)
                cache[(sym, tf)] = df
            done += 1
            bar.progress(min(done / total, 1.0))

    st.session_state["sd_rows"] = all_rows
    st.session_state["sd_cache"] = cache

rows = st.session_state.get("sd_rows", [])
cache = st.session_state.get("sd_cache", {})

if rows:
    out_df = pd.DataFrame(rows)
    out_df = out_df[out_df["Test Status"] == "Untested"].copy()
    out_df = out_df.sort_values("Zone Distance %", key=lambda s: s.abs())
    out_df["w (Pts)"] = (out_df["Entry Price"] - out_df["Stop Loss"]).abs().round(2)
    st.dataframe(out_df.drop(columns=["Symbol"]), use_container_width=True)

    if include_chart and not out_df.empty:
        pick = st.selectbox(
            "चार्ट पाहण्यासाठी Zone निवडा",
            options=list(out_df.index),
            format_func=lambda i: (
                f"{out_df.loc[i, 'Ticker']} | {out_df.loc[i, 'Time Frame']} | "
                f"{out_df.loc[i, 'Zone Type']} | w {zone_width_pts(out_df.loc[i]):.2f} | "
                f"Entry {out_df.loc[i, 'Entry Price']} | SL {out_df.loc[i, 'Stop Loss']}"
            ),
        )
        sel = out_df.loc[pick]
        df_plot = cache.get((sel["Symbol"], sel["Time Frame"]))
        if df_plot is not None and not df_plot.empty:
            fig = build_zone_figure(sel, df_plot, bars=int(chart_bars), height=480)
            st.plotly_chart(fig, use_container_width=True)
            if st.button("Post Selected Chart to Telegram"):
                ok, info = post_zone_to_telegram(sel, fig)
                (st.success if ok else st.warning)(info)

    if show_post_charts and not out_df.empty:
        st.markdown("### Post Charts (Untested Zones)")
        top_indices = list(out_df.index)[: int(post_limit)]
        for i in top_indices:
            row_sel = out_df.loc[i]
            df_p = cache.get((row_sel["Symbol"], row_sel["Time Frame"]))
            if df_p is None or df_p.empty:
                continue
            card_fig = build_zone_figure(row_sel, df_p, bars=max(24, int(chart_bars)), height=360)
            st.plotly_chart(card_fig, use_container_width=True)
            c_left, c_right = st.columns([2, 1])
            with c_left:
                st.caption(
                    f"{row_sel['Ticker']} | {row_sel['Time Frame']} | {row_sel['Zone Type']} | "
                    f"w: {zone_width_pts(row_sel):.2f} ({row_sel['SL Risk %']}%) | "
                    f"Entry ₹{row_sel['Entry Price']} | SL ₹{row_sel['Stop Loss']}"
                )
            with c_right:
                if st.button("Post Chart", key=f"post_{i}"):
                    ok, info = post_zone_to_telegram(row_sel, card_fig)
                    (st.success if ok else st.warning)(info)

    st.download_button(
        "Download CSV",
        out_df.drop(columns=["Symbol"]).to_csv(index=False).encode("utf-8"),
        "untested_zones.csv",
        "text/csv",
    )
else:
    st.caption("Scan Now दाबल्यावर फक्त Untested zones आणि स्पष्ट चार्ट येथे दिसतील.")
