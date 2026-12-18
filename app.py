import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Supply & Demand Zone Scanner", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #111111; }
    label, .stMarkdown, .stText, p, h1, h2, h3, span, div { color: #111111; }
    div[data-testid="stExpander"] {
        background-color: #f8f9fa;
        border: 1px solid #d0d7de;
        border-radius: 8px;
    }
    div.stButton > button, button[kind="formSubmit"] {
        background-color: #1f6feb;
        color: #ffffff !important;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        padding: 0.6rem 1.4rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏛️ Ravi R. Kumar S&D Scanner — 1 Boring + 1/3 Leg-Out")

SYMBOLS_50 = (
    "NSE:SBIN, NSE:LT, NSE:RELIANCE, NSE:TCS, NSE:INFY, NSE:HDFCBANK,"
    " NSE:SUNPHARMA, NSE:ICICIBANK, NSE:AXISBANK, NSE:KOTAKBANK, NSE:ETERNAL,"
    " NSE:BSE, NSE:SHRIRAMFIN, NSE:HINDALCO, NSE:HCLTECH, NSE:TATASTEEL,"
    " NSE:BHARTIARTL, NSE:BAJFINANCE, NSE:MARUTI, NSE:M&M, NSE:BAJAJ-AUTO,"
    " NSE:TRENT, NSE:APOLLOHOSP, NSE:TECHM, NSE:JSWSTEEL, NSE:MAXHEALTH,"
    " NSE:ADANIENT, NSE:EICHERMOT, NSE:BEL, NSE:INDIGO, NSE:ITC, NSE:NESTLEIND,"
    " NSE:TITAN, NSE:COALINDIA, NSE:CIPLA, NSE:ULTRACEMCO, NSE:JIOFIN,"
    " NSE:NTPC, NSE:TMPV, NSE:ADANIPORTS, NSE:HINDUNILVR, NSE:POWERGRID,"
    " NSE:HDFCLIFE, NSE:BAJAJFINSV, NSE:ONGC, NSE:GRASIM, NSE:ASIANPAINT,"
    " NSE:DRREDDY, NSE:SBILIFE, NSE:TATACONSUM"
)

SYMBOLS_NEXT_50 = (
    "NSE:DIVISLAB, NSE:TVSMOTOR, NSE:MOTHERSON, NSE:UNIONBANK, NSE:VAML,"
    " NSE:PNB, NSE:VEDL, NSE:CANBK, NSE:POWERINDIA, NSE:SIEMENS,"
    " NSE:TORNTPHARM, NSE:BANKBARODA, NSE:ADANIPOWER, NSE:SOLARINDS,"
    " NSE:ENRIN, NSE:IDEA, NSE:HAL, NSE:BOSCHLTD, NSE:HDFCAMC, NSE:MUTHOOTFIN,"
    " NSE:GAIL, NSE:WIPRO, NSE:ABB, NSE:HYUNDAI, NSE:CGPOWER, NSE:IOC, NSE:VBL,"
    " NSE:ADANIGREEN, NSE:GODREJCP, NSE:CHOLAFIN, NSE:POLYCAB, NSE:LTM,"
    " NSE:TMCV, NSE:DLF, NSE:TATAPOWER, NSE:HINDZINC, NSE:AMBUJACEM,"
    " NSE:ADANIENSOL, NSE:PFC, NSE:PIDILITIND, NSE:CUMMINSIND, NSE:BRITANNIA,"
    " NSE:ZYDUSLIFE, NSE:BPCL, NSE:MAZDOCK, NSE:DMART, NSE:JINDALSTEL,"
    " NSE:IRFC, NSE:BAJAJHLDNG, NSE:TATACAP"
)

SYMBOLS_100 = SYMBOLS_50 + ", " + SYMBOLS_NEXT_50

PRESET_SYMBOLS = {
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS",
    "Nifty 50": SYMBOLS_50,
    "Nifty Next 50": SYMBOLS_NEXT_50,
    "Nifty 100": SYMBOLS_100,
}

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
}

TIMEFRAME_CONFIG = {
    "3 Minutes": {"yf_interval": "1m", "resample_rule": "3min", "max_days": 7, "fallback_interval": "5m"},
    "5 Minutes": {"yf_interval": "5m", "resample_rule": None, "max_days": 59, "fallback_interval": None},
    "10 Minutes": {"yf_interval": "5m", "resample_rule": "10min", "max_days": 59, "fallback_interval": None},
    "15 Minutes": {"yf_interval": "15m", "resample_rule": None, "max_days": 59, "fallback_interval": None},
    "30 Minutes": {"yf_interval": "30m", "resample_rule": None, "max_days": 59, "fallback_interval": None},
    "60 Minutes": {"yf_interval": "1h", "resample_rule": None, "max_days": 729, "fallback_interval": None},
    "120 Minutes": {"yf_interval": "1h", "resample_rule": "2h", "max_days": 729, "fallback_interval": None},
}

ALL_PATTERNS = ["Demand (DBR)", "Demand (RBR)", "Supply (RBD)", "Supply (DBD)"]

VALIDATION_OPTIONS = [
    "Check Candle Behind Legin Covered",
    "Check White Area in Zone",
    "Check Legout formation",
    "Check wick in legin",
    "Include time validation",
    "Include TR > ATR",
    "Include 1 legout only",
    "Include 3 legout only",
    "Include legout covered check",
    "Include one two ka four check",
]


def map_to_yf_symbol(raw_sym: str) -> str:
    clean = raw_sym.strip().upper()
    if ":" in clean:
        _, clean = clean.split(":", 1)
    if clean in INDEX_YF_MAP:
        return INDEX_YF_MAP[clean]
    if clean.endswith(".NS") or clean.endswith(".BO") or clean.startswith("^") or "-" in clean:
        return clean
    return f"{clean}.NS"


def checkbox_group_with_select_all(label_list, key_prefix, default_selected=None):
    default_selected = default_selected or []
    all_key = f"{key_prefix}_all"
    if all_key not in st.session_state:
        st.session_state[all_key] = False

    def _toggle():
        v = st.session_state[all_key]
        for k in label_list:
            st.session_state[f"{key_prefix}_{k}"] = v

    st.checkbox("Select All", key=all_key, on_change=_toggle)
    out = []
    for item in label_list:
        k = f"{key_prefix}_{item}"
        if k not in st.session_state:
            st.session_state[k] = item in default_selected
        if st.checkbox(item, key=k):
            out.append(item)
    return out


script_type = st.radio("Select Script Type", list(PRESET_SYMBOLS.keys()), horizontal=True)
if st.session_state.get("last_script_type") != script_type:
    st.session_state["last_script_type"] = script_type
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]
if "symbols_input_box" not in st.session_state:
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

with st.expander("Select Time Intervals", expanded=True):
    selected_intervals = checkbox_group_with_select_all(list(TIMEFRAME_CONFIG.keys()), "tf", ["15 Minutes", "60 Minutes"])

with st.expander("Select Zone Types & Patterns (DBR, RBR, RBD, DBD)", expanded=False):
    selected_zone_types = checkbox_group_with_select_all(["Scan Demand", "Scan Supply"], "ztype", ["Scan Demand", "Scan Supply"])
    selected_patterns = checkbox_group_with_select_all(ALL_PATTERNS, "pat", ALL_PATTERNS)

with st.expander("Select Validation Types", expanded=False):
    selected_validations = checkbox_group_with_select_all(
        VALIDATION_OPTIONS,
        "val",
        [
            "Check Candle Behind Legin Covered",
            "Check White Area in Zone",
            "Check Legout formation",
            "Check wick in legin",
            "Include legout covered check",
        ],
    )

with st.form("scanner_form", clear_on_submit=False):
    symbols_text = st.text_input("You can edit these symbols if needed (comma-separated):", key="symbols_input_box")
    st.caption("Boring locked to **1** | Leg-Out **1 किंवा 3** दोन्ही मान्य | Strict Fresh Zone.")
    max_distance_pct = st.number_input("Current price to zone entry price distance in %", min_value=0.1, max_value=100.0, value=30.0, step=1.0)

    q1, q2, q3 = st.columns(3)
    quick_white_area = q1.checkbox("White Area Validation", value=True)
    quick_tr_atr = q2.checkbox("TR > ATR Validation", value=True)
    quick_124 = q3.checkbox("1-2-4 Validation", value=False)

    scan_period_days = st.slider("Select Scan period days", min_value=5, max_value=730, value=180, step=5)
    only_strong_zones = st.checkbox("Show ONLY Strong zones", value=True)
    include_chart = st.checkbox("Include stacked charts (one below another)", value=True)
    max_charts_show = st.number_input("Max stacked charts to display", min_value=1, max_value=50, value=15, step=1)

    with st.expander("⚙️ Boring & Impulse Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        base_tol_ratio = c1.slider("Boring High-Low / Leg-In (<=0.50)", 0.20, 0.50, 0.50, 0.05)
        leg_out_min_mult = c2.slider("Min Leg-Out / Leg-In Range", 1.25, 3.00, 1.50, 0.05)
        one_two_four_mult = c3.slider("1-2-4 Multiplier", 1.5, 6.0, 4.0, 0.5)

    scan_submitted = st.form_submit_button("🔍 Scan Now", use_container_width=True)

active_validations = list(selected_validations)
if quick_white_area and "Check White Area in Zone" not in active_validations:
    active_validations.append("Check White Area in Zone")
if quick_tr_atr and "Include TR > ATR" not in active_validations:
    active_validations.append("Include TR > ATR")
if quick_124 and "Include one two ka four check" not in active_validations:
    active_validations.append("Include one two ka four check")
