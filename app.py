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
    div[data-testid="stExpander"] { background-color: #f8f9fa; border: 1px solid #d0d7de; border-radius: 8px; }
    div.stButton > button, button[kind="formSubmit"] {
        background-color: #1f6feb; color: #ffffff !important; border: 1px solid #1f6feb;
        border-radius: 8px; padding: 0.6rem 1.4rem; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏛️ Ravi R. Kumar S&D Scanner — ONLY Fresh 1B")

MCAP_50L_CR = (
    "NSE:SUNPHARMA, NSE:BANKBARODA, NSE:SBIN, NSE:UNITDSPR, NSE:SHRIRAMFIN, NSE:IOC, NSE:HINDZINC,"
    " NSE:MARICO, NSE:BAJFINANCE, NSE:NTPC, NSE:MAXHEALTH, NSE:GAIL, NSE:PFC, NSE:HINDALCO, NSE:CHOLAFIN,"
    " NSE:JSWSTEEL, NSE:ADANIGREEN, NSE:HCLTECH, NSE:ONGC, NSE:VBL, NSE:BPCL, NSE:KOTAKBANK, NSE:COALINDIA,"
    " NSE:RELIANCE, NSE:TVSMOTOR, NSE:HDFCAMC, NSE:SBILIFE, NSE:BHEL, NSE:POWERGRID, NSE:ADANIPORTS, NSE:LODHA,"
    " NSE:JINDALSTEL, NSE:ETERNAL, NSE:CUMMINSIND, NSE:DRREDDY, NSE:M&M, NSE:BEL, NSE:HDFCLIFE, NSE:ICICIBANK,"
    " NSE:MOTHERSON, NSE:AXISBANK, NSE:BHARTIARTL, NSE:INDUSINDBK, NSE:TORNTPOWER, NSE:OIL, NSE:PETRONET,"
    " NSE:HINDPETRO, NSE:ICICIGI, NSE:JSWENERGY, NSE:SRF, NSE:DABUR, NSE:SBICARD, NSE:HAVELLS, NSE:AMBUJACEM,"
    " NSE:INDUSTOWER"
)
MCAP_1L_CR = (
    "NSE:GROWW, NSE:LUPIN, NSE:COFORGE, NSE:NYKAA, NSE:JPL, NSE:MANIPALHOS, NSE:AUROPHARMA, NSE:LENSKART,"
    " NSE:GVT&D, NSE:WELCORP, NSE:JSL, NSE:KALYANKJIL, NSE:POLICYBZR, NSE:ASTERDM, NSE:FORTIS, NSE:COROMANDEL,"
    " NSE:RBLBANK, NSE:GLAND, NSE:OBEROIRLTY, NSE:ASHOKLEY, NSE:TATACOMM, NSE:GODREJPROP, NSE:BHARATFORG,"
    " NSE:NAUKRI, NSE:SONACOMS, NSE:PRESTIGE, NSE:UNOMINDA, NSE:RADICO, NSE:PHOENIXLTD"
)

SYMBOLS_50 = MCAP_50L_CR
SYMBOLS_NEXT_50 = MCAP_1L_CR
PRESET_SYMBOLS = {
    "50L Cr Group": MCAP_50L_CR,
    "1L Cr Group": MCAP_1L_CR,
    "Both Groups (84)": MCAP_50L_CR + ", " + MCAP_1L_CR,
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:SENSEX",
}
INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN",
}
TIMEFRAME_CONFIG = {
    "3 Minutes": {"yf_interval": "1m", "resample_rule": "3min", "max_days": 7, "use_max": False, "fallback_interval": "5m"},
    "5 Minutes": {"yf_interval": "5m", "resample_rule": None, "max_days": 59, "use_max": False, "fallback_interval": None},
    "10 Minutes": {"yf_interval": "5m", "resample_rule": "10min", "max_days": 59, "use_max": False, "fallback_interval": None},
    "15 Minutes": {"yf_interval": "15m", "resample_rule": None, "max_days": 59, "use_max": False, "fallback_interval": None},
    "30 Minutes": {"yf_interval": "30m", "resample_rule": None, "max_days": 59, "use_max": False, "fallback_interval": None},
    "60 Minutes": {"yf_interval": "1h", "resample_rule": None, "max_days": 729, "use_max": False, "fallback_interval": None},
    "120 Minutes": {"yf_interval": "1h", "resample_rule": "2h", "max_days": 729, "use_max": False, "fallback_interval": None},
    "Daily": {"yf_interval": "1d", "resample_rule": None, "max_days": None, "use_max": True, "fallback_interval": None},
    "Weekly": {"yf_interval": "1wk", "resample_rule": None, "max_days": None, "use_max": True, "fallback_interval": None},
}
ALL_PATTERNS = ["Demand (DBR)", "Demand (RBR)", "Supply (RBD)", "Supply (DBD)"]
VALIDATION_OPTIONS = [
    "Check Candle Behind Legin Covered", "Check White Area in Zone", "Check Legout formation",
    "Check wick in legin", "Include TR > ATR", "Include 1 legout only", "Include 3 legout only",
    "Include legout covered check", "Include one two ka four check",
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


def classify_distance_bucket(dist_pct: float) -> str:
    if dist_pct <= 3.0:
        return "Near (<=3%)"
    if dist_pct <= 10.0:
        return "Near-Far (3-10%)"
    if dist_pct <= 25.0:
        return "Far (10-25%)"
    return "Distant (>25%)"


def classify_age_bucket(formed_ts: float, latest_ts: float) -> tuple[str, int]:
    age_days = max(0, int((latest_ts - formed_ts) // 86400))
    if age_days <= 7:
        return "Recent (<=7d)", age_days
    if age_days <= 30:
        return "Mid-Age (7-30d)", age_days
    if age_days <= 180:
        return "Old (30-180d)", age_days
    return "Deep History (>180d)", age_days
