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
    "Select Zone Statuses",
    ["Untested", "Tested", "Broken"],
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
include_chart = st.checkbox("Include chart", value=True)

if st.button("Scan Now", type="primary"):
    symbols = normalize_nse_symbols(raw_symbols)
    active_tfs = time_intervals or ["15m"]
    active_statuses = zone_statuses or ["Untested"]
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
                zone_statuses=active_statuses,
                zone_types=zone_types,
                validation_types=validation_types,
                exclude_price_touch=exclude_price_touch,
                touch_buffer_pct=float(touch_buffer_pct),
            )
            if rows:
                all_rows.extend(rows)
                cache[(sym, tf)] = df
            done += 1
            bar.progress(min(done / total, 1.0))

    st.session_state["sd_rows"] = all_rows
    st.session_state["sd_cache"] = cache

rows = st.session_state.get("sd_rows", [])
cache = st.session_state.get("sd_cache", {})

if rows:
    out_df = pd.DataFrame(rows).sort_values("Zone Distance %", key=lambda s: s.abs())
    st.dataframe(out_df.drop(columns=["Symbol"]), use_container_width=True)

    if include_chart:
        pick = st.selectbox(
            "चार्ट पाहण्यासाठी Zone निवडा",
            options=list(out_df.index),
            format_func=lambda i: (
                f"{out_df.loc[i, 'Ticker']} | {out_df.loc[i, 'Time Frame']} | "
                f"{out_df.loc[i, 'Zone Type']} | Entry {out_df.loc[i, 'Entry Price']} | "
                f"SL {out_df.loc[i, 'Stop Loss']}"
            ),
        )
        sel = out_df.loc[pick]
        df_plot = cache.get((sel["Symbol"], sel["Time Frame"]))
        if df_plot is not None and not df_plot.empty:
            tail = df_plot.tail(120)
            fig = go.Figure(
                go.Candlestick(
                    x=tail.index,
                    open=tail["Open"],
                    high=tail["High"],
                    low=tail["Low"],
                    close=tail["Close"],
                )
            )
            fig.add_hline(
                y=float(sel["Entry Price"]),
                line_dash="dash",
                line_color="green",
                annotation_text=f"Entry: ₹{sel['Entry Price']}",
            )
            fig.add_hline(
                y=float(sel["Stop Loss"]),
                line_dash="dot",
                line_color="red",
                annotation_text=f"SL: ₹{sel['Stop Loss']}",
            )
            fig.update_layout(
                title=f"{sel['Ticker']} ({sel['Time Frame']}) — {sel['Zone Type']} | SL: ₹{sel['Stop Loss']}",
                xaxis_rangeslider_visible=False,
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download CSV",
        out_df.drop(columns=["Symbol"]).to_csv(index=False).encode("utf-8"),
        "zones.csv",
        "text/csv",
    )
else:
    st.caption("Scan Now दाबल्यावर Pre-Touch zones आणि चार्ट येथे दिसतील.")
