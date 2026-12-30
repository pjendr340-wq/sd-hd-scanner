import pandas as pd
import streamlit as st
from std_engine import (
    NIFTY_50_SYMBOLS,
    NIFTY_NEXT_50_SYMBOLS,
    format_preset_text,
    normalize_nse_symbols,
    scan_zones_for_symbol,
)

st.set_page_config(page_title="Demand-Supply Zone Scanner", layout="wide")
st.markdown("## Demand-Supply Zone Scanner")

PRESETS = {
    "Nifty 50": format_preset_text(NIFTY_50_SYMBOLS),
    "Nifty Next 50": format_preset_text(NIFTY_NEXT_50_SYMBOLS),
    "Nifty 50 + Next 50": format_preset_text(NIFTY_50_SYMBOLS + NIFTY_NEXT_50_SYMBOLS),
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, RELIANCE, TCS",
}

preset_choice = st.radio("Select Symbol Preset", list(PRESETS.keys()), horizontal=True)
raw_symbols = st.text_area(
    "Symbols (comma-separated, edit if needed):",
    value=PRESETS[preset_choice],
    height=90,
)

col1, col2, col3 = st.columns(3)
with col1:
    timeframe = st.selectbox("Time Frame", ["3m", "5m", "10m", "15m", "30m", "1h", "2h"], index=3)
with col2:
    max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=6, value=3)
with col3:
    max_distance_pct = st.number_input("Max Zone Distance %", min_value=0.2, max_value=50.0, value=3.0, step=0.2)

use_atr_filter = st.checkbox("TR / ATR Leg Strength Filter", value=True)

if st.button("Scan Zones", type="primary"):
    symbols = normalize_nse_symbols(raw_symbols)
    all_rows = []
    progress = st.progress(0)

    for idx, sym in enumerate(symbols, start=1):
        all_rows.extend(
            scan_zones_for_symbol(
                symbol=sym,
                timeframe=timeframe,
                max_base_candles=int(max_base_candles),
                use_atr_filter=use_atr_filter,
                max_distance_pct=float(max_distance_pct),
            )
        )
        progress.progress(idx / len(symbols))

    if all_rows:
        out_df = pd.DataFrame(all_rows).sort_values("Zone Distance %", key=lambda s: s.abs())
        st.dataframe(out_df, use_container_width=True)
        st.download_button(
            "Download CSV",
            out_df.to_csv(index=False).encode("utf-8"),
            file_name=f"sd_{preset_choice.lower().replace(' ', '_')}_{timeframe}.csv",
            mime="text/csv",
        )
    else:
        st.info("या टाइमफ्रेम आणि distance मर्यादेत fresh zone सापडला नाही.")
