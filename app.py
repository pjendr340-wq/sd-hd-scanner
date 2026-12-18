import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------
# 1. पेज सेटअप आणि Clean White UI स्टायलिंग
# ---------------------------------------------------------
st.set_page_config(page_title="Supply & Demand Zone Scanner", layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
        color: #111111;
    }
    label, .stMarkdown, .stText, p, h1, h2, h3, span, div {
        color: #111111;
    }
    div[data-testid="stExpander"] {
        background-color: #f8f9fa;
        border: 1px solid #d0d7de;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] summary {
        color: #111111 !important;
        font-weight: 600;
    }
    div.stButton > button {
        background-color: #1f6feb;
        color: #ffffff !important;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        padding: 0.55rem 1.4rem;
        font-weight: 700;
    }
    div.stButton > button:hover {
        background-color: #1558c0;
        border-color: #1558c0;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏛️ Institutional Supply & Demand Zone Scanner")

# ---------------------------------------------------------
# 2. प्रीसेट सिंबल याद्या आणि टाइम फ्रेम्स
# ---------------------------------------------------------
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

SYMBOLS_250 = (
    "NSE:SBIN, NSE:MAHABANK, NSE:LT, NSE:SWIGGY, NSE:RELIANCE, NSE:TCS,"
    " NSE:APLAPOLLO, NSE:INFY, NSE:HDFCBANK, NSE:SUNPHARMA, NSE:ICICIBANK,"
    " NSE:PATANJALI, NSE:AXISBANK, NSE:KOTAKBANK, NSE:LAURUSLABS, NSE:ETERNAL,"
    " NSE:BSE, NSE:DIVISLAB, NSE:MCX, NSE:TVSMOTOR, NSE:SHRIRAMFIN, NSE:BHEL,"
    " NSE:HINDALCO, NSE:PIIND, NSE:HCLTECH, NSE:TATASTEEL, NSE:MOTHERSON,"
    " NSE:UNIONBANK, NSE:VAML, NSE:GROWW, NSE:GLENMARK, NSE:BHARTIARTL,"
    " NSE:RADICO, NSE:KALYANKJIL, NSE:PNB, NSE:BAJFINANCE, NSE:VEDL,"
    " NSE:MARUTI, NSE:M&M, NSE:CANBK, NSE:BAJAJ-AUTO, NSE:POWERINDIA,"
    " NSE:TRENT, NSE:PAYTM, NSE:SIEMENS, NSE:CRISIL, NSE:TORNTPHARM, NSE:TECHM,"
    " NSE:APOLLOHOSP, NSE:BANKBARODA, NSE:JSWSTEEL, NSE:MAXHEALTH,"
    " NSE:HINDPETRO, NSE:ADANIENT, NSE:ADANIPOWER, NSE:LENSKART, NSE:AUBANK,"
    " NSE:BANKINDIA, NSE:COFORGE, NSE:SOLARINDS, NSE:EICHERMOT, NSE:BEL,"
    " NSE:IDEA, NSE:ENRIN, NSE:INDUSINDBK, NSE:INDIGO, NSE:HAL, NSE:BOSCHLTD,"
    " NSE:HEROMOTOCO, NSE:LUPIN, NSE:HDFCAMC, NSE:MUTHOOTFIN, NSE:LTF,"
    " NSE:GVT&D, NSE:MPHASIS, NSE:ITC, NSE:GAIL, NSE:BIOCON, NSE:WIPRO,"
    " NSE:POLICYBZR, NSE:INDHOTEL, NSE:CONCOR, NSE:NESTLEIND, NSE:MEESHO,"
    " NSE:ASTERDM, NSE:APARINDS, NSE:DIXON, NSE:WAAREEENER, NSE:ABB,"
    " NSE:HINDCOPPER, NSE:INDIANB, NSE:PERSISTENT, NSE:HYUNDAI, NSE:PREMIERENE,"
    " NSE:TITAN, NSE:CGPOWER, NSE:COALINDIA, NSE:IOC, NSE:CIPLA, NSE:VBL,"
    " NSE:ULTRACEMCO, NSE:ADANIGREEN, NSE:FEDERALBNK, NSE:GODREJCP, NSE:JIOFIN,"
    " NSE:SUZLON, NSE:NTPC, NSE:SAIL, NSE:CHOLAFIN, NSE:POLYCAB, NSE:TMPV,"
    " NSE:LTM, NSE:ADANIPORTS, NSE:LGEINDIA, NSE:HINDUNILVR, NSE:FORTIS,"
    " NSE:NATIONALUM, NSE:DLF, NSE:TMCV, NSE:OFSS, NSE:TATAPOWER, NSE:HINDZINC,"
    " NSE:POWERGRID, NSE:AMBUJACEM, NSE:LODHA, NSE:GODREJPROP, NSE:BHARATFORG,"
    " NSE:ADANIENSOL, NSE:IDFCFIRSTB, NSE:MOTILALOFS, NSE:HDFCLIFE, NSE:LICI,"
    " NSE:ASHOKLEY, NSE:AUROPHARMA, NSE:ONGC, NSE:PFC, NSE:BAJAJFINSV,"
    " NSE:MANKIND, NSE:GRASIM, NSE:ASIANPAINT, NSE:GMRAIRPORT, NSE:PIDILITIND,"
    " NSE:YESBANK, NSE:DRREDDY, NSE:UNITDSPR, NSE:NAM-INDIA, NSE:INDUSTOWER,"
    " NSE:NYKAA, NSE:SBILIFE, NSE:CUMMINSIND, NSE:UNOMINDA, NSE:BRITANNIA,"
    " NSE:ZYDUSLIFE, NSE:PHOENIXLTD, NSE:BPCL, NSE:MAZDOCK, NSE:BDL, NSE:DMART,"
    " NSE:VOLTAS, NSE:VMM, NSE:SCHAEFFLER, NSE:COCHINSHIP, NSE:SUPREMEIND,"
    " NSE:360ONE, NSE:JSWINFRA, NSE:KEI, NSE:ALKEM, NSE:PETRONET, NSE:JINDALSTEL,"
    " NSE:ENDURANCE, NSE:MARICO, NSE:LICHSGFIN, NSE:EXIDEIND, NSE:JUBLFOOD,"
    " NSE:COROMANDEL, NSE:RVNL, NSE:MFSL, NSE:NAUKRI, NSE:ANTHEM, NSE:IPCALAB,"
    " NSE:MEDANTA, NSE:TATACONSUM, NSE:KPRMILL, NSE:UPL, NSE:OIL, NSE:ITCHOTELS,"
    " NSE:PAGEIND, NSE:IRFC, NSE:GODFRYPHLP, NSE:JSWENERGY, NSE:BAJAJHFL,"
    " NSE:ABCAPITAL, NSE:BLUESTARCO, NSE:PRESTIGE, NSE:TIINDIA, NSE:GODREJIND,"
    " NSE:AJANTPHARM, NSE:RECLTD, NSE:HAVELLS, NSE:COLPAL, NSE:NMDC,"
    " NSE:BAJAJHLDNG, NSE:NHPC, NSE:FLUOROCHEM, NSE:ASTRAL, NSE:ICICIGI,"
    " NSE:LTTS, NSE:SRF, NSE:SHREECEM, NSE:DABUR, NSE:GLAXO, NSE:IREDA,"
    " NSE:OBEROIRLTY, NSE:SBICARD, NSE:TATACOMM, NSE:PIRAMALFIN, NSE:M&MFIN,"
    " NSE:HUDCO, NSE:MRF, NSE:AIAENG, NSE:ICICILIFE, NSE:IRCTC, NSE:ICICIAMC,"
    " NSE:ATGL, NSE:LLOYDSME, NSE:DALBHARAT, NSE:THERMAX, NSE:BALKRISIND,"
    " NSE:HDBFS, NSE:NH, NSE:NLCINDIA, NSE:HEXT, NSE:BHARTIHEXA, NSE:TORNTPOWER,"
    " NSE:IOB, NSE:TATAINVEST, NSE:UBL, NSE:JKCEMENT, NSE:BERGEPAINT, NSE:GICRE,"
    " NSE:EMBASSY, NSE:NTPCGREEN, NSE:FACT, NSE:ABBOTINDIA, NSE:SUNDARMFIN,"
    " NSE:TATACAP, NSE:AIIL, NSE:JSL, NSE:ESCORTS, NSE:LINDEINDIA"
)

PRESET_SYMBOLS = {
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS",
    "Nifty 50": SYMBOLS_50,
    "Nifty Next 50": SYMBOLS_NEXT_50,
    "Nifty 100": SYMBOLS_100,
    "250 Stocks List": SYMBOLS_250,
}

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "^NSEMDCP50",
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
    if default_selected is None:
        default_selected = []
    select_all_key = f"{key_prefix}_all"
    if select_all_key not in st.session_state:
        st.session_state[select_all_key] = False

    def toggle_all():
        val = st.session_state[select_all_key]
        for item in label_list:
            st.session_state[f"{key_prefix}_{item}"] = val

    st.checkbox("Select All", key=select_all_key, on_change=toggle_all)
    selected = []
    for item in label_list:
        item_key = f"{key_prefix}_{item}"
        if item_key not in st.session_state:
            st.session_state[item_key] = item in default_selected
        if st.checkbox(item, key=item_key):
            selected.append(item)
    return selected


# ---------------------------------------------------------
# 3. UI Controls
# ---------------------------------------------------------
script_type = st.radio("Select Script Type", list(PRESET_SYMBOLS.keys()), horizontal=True)

if st.session_state.get("last_script_type") != script_type:
    st.session_state["last_script_type"] = script_type
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

if "symbols_input_box" not in st.session_state:
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

symbols_text = st.text_input("You can edit these symbols if needed (comma-separated):", key="symbols_input_box")
max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=6, value=2, step=1)
max_distance_pct = st.number_input("Current price to zone entry price distance in %", min_value=0.1, max_value=100.0, value=15.0, step=0.5)

with st.expander("Select Time Intervals", expanded=True):
    selected_intervals = checkbox_group_with_select_all(list(TIMEFRAME_CONFIG.keys()), "tf", ["15 Minutes", "60 Minutes"])

with st.expander("Select Zone Statuses", expanded=False):
    selected_statuses = checkbox_group_with_select_all(["Fresh Zone", "Target Zone", "Stoploss Zone", "Tested Zone"], "status", ["Fresh Zone", "Target Zone"])

with st.expander("Select Zone Types & Patterns (DBR, RBR, RBD, DBD)", expanded=False):
    selected_zone_types = checkbox_group_with_select_all(["Scan Demand", "Scan Supply"], "ztype", ["Scan Demand", "Scan Supply"])
    selected_patterns = checkbox_group_with_select_all(ALL_PATTERNS, "pat", ALL_PATTERNS)

with st.expander("Select Validation Types", expanded=False):
    selected_validations = checkbox_group_with_select_all(VALIDATION_OPTIONS, "val", [])

st.markdown("**Quick Rule Checkboxes:**")
q1, q2, q3 = st.columns(3)
quick_white_area = q1.checkbox("White Area Validation", value=False)
quick_tr_atr = q2.checkbox("TR > ATR Validation", value=False)
quick_124 = q3.checkbox("1-2-4 Validation", value=False)

active_validations = list(selected_validations)
if quick_white_area and "Check White Area in Zone" not in active_validations:
    active_validations.append("Check White Area in Zone")
if quick_tr_atr and "Include TR > ATR" not in active_validations:
    active_validations.append("Include TR > ATR")
if quick_124 and "Include one two ka four check" not in active_validations:
    active_validations.append("Include one two ka four check")

scan_period_days = st.slider("Select Scan period days", min_value=5, max_value=730, value=120, step=5)
include_chart = st.checkbox("Include chart", value=True)

with st.expander("⚙️ Candle Body, ATR & 1-2-4 Parameters", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    base_tol_ratio = c1.slider("बेस कॅन्डल कमाल रेंज (BASE_TOL)", 0.2, 0.95, 0.65, 0.05)
    imp_ratio = c2.slider("Leg-In व Leg-Out किमान बॉडी % (IMP_RATIO)", 0.25, 0.90, 0.45, 0.05)
    one_two_four_mult = c3.slider("1-2-4 विस्तार गुणांक", 1.5, 6.0, 3.0, 0.5)
    continuation_imp_relax = c4.checkbox("Continuation साठी थोडा सैल Impulse", value=False)

scan_clicked = st.button("🔍 Scan Now")


# ---------------------------------------------------------
# 4. डेटा लोडिंग आणि इंडिकेटर्स
# ---------------------------------------------------------
def _clean_ohlc(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(set(cols)):
        return pd.DataFrame()
    df = df[cols].dropna()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df


def _resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg_dict = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg_dict["Volume"] = "sum"
    return df.resample(rule).agg(agg_dict).dropna(subset=["Open", "High", "Low", "Close"])


@st.cache_data(ttl=300)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    effective_days = min(days, cfg["max_days"])
    try:
        raw = yf.download(yf_symbol, period=f"{effective_days}d", interval=cfg["yf_interval"], progress=False, auto_adjust=False, threads=False)
        df = _clean_ohlc(raw)
        if df.empty and cfg["fallback_interval"]:
            raw_fb = yf.download(yf_symbol, period=f"{min(days, 59)}d", interval=cfg["fallback_interval"], progress=False, auto_adjust=False, threads=False)
            df = _clean_ohlc(raw_fb)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा मिळाला नाही"
        if cfg["resample_rule"]:
            df = _resample_ohlc(df, cfg["resample_rule"])
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): Resample नंतर डेटा रिकामा"
        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol} ({interval_label}): {exc}"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Range"] = df["High"] - df["Low"]
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["Avg_Range_20"] = df["Range"].rolling(20, min_periods=1).mean().shift(1).fillna(df["Range"])
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14, min_periods=1).mean()
    return df
# ---------------------------------------------------------
# 5. कॅन्डलस्टिक व Validation नियम
# ---------------------------------------------------------
def is_bullish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng = float(row["Range"])
    body = float(row["Close"] - row["Open"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def is_bearish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng = float(row["Range"])
    body = float(row["Open"] - row["Close"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def validate_one_two_ka_four(is_demand: bool, leg_out: pd.Series, base_slice: pd.DataFrame, risk: float, mult_target: float = 3.0) -> bool:
    base_unit = max(float(base_slice["Range"].mean()), risk, 1e-9)
    legout_2x_ok = float(leg_out["Range"]) >= (1.5 * base_unit)
    impulse_move = (float(leg_out["Close"]) - float(base_slice["High"].max())) if is_demand else (float(base_slice["Low"].min()) - float(leg_out["Close"]))
    return bool(legout_2x_ok and impulse_move >= (mult_target * base_unit))


def validate_white_area(is_demand: bool, leg_in: pd.Series, base_slice: pd.DataFrame, leg_out: pd.Series) -> bool:
    clean_base = float(base_slice["Body"].sum()) <= (float(base_slice["Range"].sum()) * 0.70)
    if is_demand:
        return bool(float(leg_out["Close"]) > max(float(leg_in["High"]), float(base_slice["High"].max())) and clean_base)
    return bool(float(leg_out["Close"]) < min(float(leg_in["Low"]), float(base_slice["Low"].min())) and clean_base)


def validate_tr_gt_atr(leg_in: pd.Series, base_slice: pd.DataFrame, leg_out: pd.Series):
    legin_tr_ok = bool(leg_in["TR"] > leg_in["ATR"])
    legout_tr_ok = bool(leg_out["TR"] > leg_out["ATR"])
    all_tr_ok = bool(legout_tr_ok and (legin_tr_ok or float(base_slice["TR"].max()) > float(base_slice["ATR"].max())))
    return legin_tr_ok, legout_tr_ok, all_tr_ok


# ---------------------------------------------------------
# 6. सप्लाई / डिमांड झोन स्कॅनर (चारही पॅटर्न)
# ---------------------------------------------------------
def scan_zones_for_df(
    df: pd.DataFrame, display_symbol: str, interval_label: str, max_bases: int,
    base_tol: float, imp_ratio: float, dist_limit_pct: float, allowed_statuses: list,
    allowed_types: list, allowed_patterns: list, validations: list,
    one_two_four_mult: float, continuation_relax: bool = False,
):
    results = []
    if len(df) < max_bases + 10:
        return results

    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)

    for leg_in_idx in range(2, len(df) - 2):
        leg_in = df.iloc[leg_in_idx]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        avg_rng = float(leg_in["Avg_Range_20"])
        leg_in_bull = is_bullish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        leg_in_bear = is_bearish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        if not (leg_in_bull or leg_in_bear):
            continue

        behind_legin = df.iloc[leg_in_idx - 1]

        for b_count in range(1, max_bases + 1):
            base_start, base_end = leg_in_idx + 1, leg_in_idx + 1 + b_count
            if base_end >= len(df):
                continue

            base_slice = df.iloc[base_start:base_end]
            if len(base_slice) != b_count or (base_slice["Range"] > leg_in_rng * base_tol).any():
                continue

            leg_out = df.iloc[base_end]
            leg_out_rng = float(leg_out["Range"])
            if leg_out_rng <= 0:
                continue

            is_cont = (leg_in_bull and float(leg_out["Close"]) > float(leg_out["Open"])) or (
                leg_in_bear and float(leg_out["Close"]) < float(leg_out["Open"])
            )
            relax_out = continuation_relax and is_cont
            leg_out_bull = is_bullish_impulse_candle(leg_out, float(leg_out["Avg_Range_20"]), imp_ratio, relaxed=relax_out)
            leg_out_bear = is_bearish_impulse_candle(leg_out, float(leg_out["Avg_Range_20"]), imp_ratio, relaxed=relax_out)

            if leg_out_bull and "Scan Demand" in allowed_types:
                zone_type, is_demand = ("Demand (RBR)" if leg_in_bull else "Demand (DBR)"), True
            elif leg_out_bear and "Scan Supply" in allowed_types:
                zone_type, is_de
# ---------------------------------------------------------
# 5. कॅन्डलस्टिक व Validation नियम
# ---------------------------------------------------------
def is_bullish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng, body = float(row["Range"]), float(row["Close"] - row["Open"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def is_bearish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng, body = float(row["Range"]), float(row["Open"] - row["Close"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def validate_one_two_ka_four(is_demand: bool, leg_out: pd.Series, base_slice: pd.DataFrame, risk: float, mult_target: float = 3.0) -> bool:
    base_unit = max(float(base_slice["Range"].mean()), risk, 1e-9)
    impulse_move = (float(leg_out["Close"]) - float(base_slice["High"].max())) if is_demand else (float(base_slice["Low"].min()) - float(leg_out["Close"]))
    return bool(float(leg_out["Range"]) >= (1.5 * base_unit) and impulse_move >= (mult_target * base_unit))


def validate_white_area(is_demand: bool, leg_in: pd.Series, base_slice: pd.DataFrame, leg_out: pd.Series) -> bool:
    clean_base = float(base_slice["Body"].sum()) <= (float(base_slice["Range"].sum()) * 0.70)
    if is_demand:
        return bool(float(leg_out["Close"]) > max(float(leg_in["High"]), float(base_slice["High"].max())) and clean_base)
    return bool(float(leg_out["Close"]) < min(float(leg_in["Low"]), float(base_slice["Low"].min())) and clean_base)


def validate_tr_gt_atr(leg_in: pd.Series, base_slice: pd.DataFrame, leg_out: pd.Series):
    legin_tr_ok, legout_tr_ok = bool(leg_in["TR"] > leg_in["ATR"]), bool(leg_out["TR"] > leg_out["ATR"])
    return legin_tr_ok, legout_tr_ok, bool(legout_tr_ok and (legin_tr_ok or float(base_slice["TR"].max()) > float(base_slice["ATR"].max())))


# ---------------------------------------------------------
# 6. Fresh Zone Scanner (DBR, RBR, RBD, DBD)
# ---------------------------------------------------------
def scan_zones_for_df(
    df: pd.DataFrame, display_symbol: str, interval_label: str, max_bases: int,
    base_tol: float, imp_ratio: float, dist_limit_pct: float, allowed_statuses: list,
    allowed_types: list, allowed_patterns: list, validations: list,
    one_two_four_mult: float, continuation_relax: bool = False,
):
    results = []
    if len(df) < max_bases + 10:
        return results

    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)

    for leg_in_idx in range(2, len(df) - 2):
        leg_in = df.iloc[leg_in_idx]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        avg_rng = float(leg_in["Avg_Range_20"])
        leg_in_bull = is_bullish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        leg_in_bear = is_bearish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        if not (leg_in_bull or leg_in_bear):
            continue

        behind_legin = df.iloc[leg_in_idx - 1]

        for b_count in range(1, max_bases + 1):
            base_start, base_end = leg_in_idx + 1, leg_in_idx + 1 + b_count
            if base_end >= len(df):
                continue

            base_slice = df.iloc[base_start:base_end]
            if len(base_slice) != b_count or (base_slice["Range"] > leg_in_rng * base_tol).any():
                continue

            leg_out = df.iloc[base_end]
            leg_out_rng = float(leg_out["Range"])
            if leg_out_rng <= 0:
                continue

            is_cont = (leg_in_bull and float(leg_out["Close"]) > float(leg_out["Open"])) or (
                leg_in_bear and float(leg_out["Close"]) < float(leg_out["Open"])
            )
            relax_out = continuation_relax and is_cont
            leg_out_bull = is_bullish_impulse_candle(leg_out, float(leg_out["Avg_Range_20"]), imp_ratio, relaxed=relax_out)
            leg_out_bear = is_bearish_impulse_candle(leg_out, float(leg_out["Avg_Range_20"]), imp_ratio, relaxed=relax_out)

            if leg_out_bull and "Scan Demand" in allowed_types:
                zone_type, is_demand = ("Demand (RBR)" if leg_in_bull else "Demand (DBR)"), True
            elif leg_out_bear and "Scan Supply" in allowed_types:
                zone_type, is_demand = ("Supply (DBD)" if leg_in_bear else "Supply (RBD)"), False
            else:
                continue

            if zone_type not in pat_set:
                continue

            base_high, base_low = float(base_slice["High"].max()), float(base_slice["Low"].min())
            if is_demand:
                zone_top = max(base_high, float(leg_in["Close"])) if leg_in_bull else base_high
                zone_bottom = min(base_low, float(leg_in["Low"]))
                entry_price = zone_top
            else:
                zone_bottom = min(base_low, float(leg_in["Close"])) if leg_in_bear else base_low
                zone_top = max(base_high, float(leg_in["High"]))
                entry_price = zone_bottom

            risk = max(abs(zone_top - zone_bottom), leg_out_rng * 0.25, 1e-6)
            dist_pct = abs(current_price - entry_price) / current_price * 100.0
            if dist_pct > dist_limit_pct:
                continue

            after_slice = df.iloc[base_end + 1:]
            legout_count = 1
            for _, r in after_slice.iterrows():
                ok_dir = is_bullish_impulse_candle(r, float(r["Avg_Range_20"]), imp_ratio) if is_demand else is_bearish_impulse_candle(r, float(r["Avg_Range_20"]), imp_ratio)
                if ok_dir:
                    legout_count += 1
                else:
                    break

            if "Check Candle Behind Legin Covered" in val_set:
                if is_demand and not (float(leg_in["High"]) >= float(behind_legin["High"])):
                    continue
                if (not is_demand) and not (float(leg_in["Low"]) <= float(behind_legin["Low"])):
                    continue
            if "Check White Area in Zone" in val_set and not validate_white_area(is_demand, leg_in, base_slice, leg_out):
                continue
            if "Check Legout formation" in val_set and legout_count < 1:
                continue
            if "Check wick in legin" in val_set:
                up_w = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
                lo_w = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])
                if max(up_w, lo_w) > float(leg_in["Body"]) * 0.6:
                    continue
            if "Include time validation" in val_set and b_count > max_bases:
                continue
            if "Include TR > ATR" in val_set and not validate_tr_gt_atr(leg_in, base_slice, leg_out)[2]:
                continue
            if "Include 1 legout only" in val_set and legout_count != 1:
                continue
            if "Include 3 legout only" in val_set and legout_count != 3:
                continue
            if "Include legout covered check" in val_set and not after_slice.empty:
                if is_demand and float(after_slice["Low"].min()) < zone_bottom:
                    continue
                if (not is_demand) and float(after_slice["High"].max()) > zone_top:
                    continue
            if "Include one two ka four check" in val_set and not validate_one_two_ka_four(is_demand, leg_out, base_slice, risk, one_two_four_mult):
                continue

            # १००% Fresh Zone नियम: कधीही Touch/Breach झालेला नाही आणि CMP आत/पलीकडे नाही
            if is_demand:
                touched = (not after_slice.empty) and bool((after_slice["Low"] <= zone_top).any())
                cmp_blocked = current_price <= zone_top
            else:
                touched = (not after_slice.empty) and bool((after_slice["High"] >= zone_bottom).any())
                cmp_blocked = current_price >= zone_bottom

            if touched or cmp_blocked or ("Fresh Zone" not in allowed_statuses):
                continue

            results.append({
                "Symbol": display_symbol, "Interval": interval_label, "Type": zone_type,
                "Status": "Fresh Zone", "Base Candles": b_count, "Legout Count": legout_count,
                "CMP": round(current_price, 2), "Zone Top": round(zone_top, 2),
                "Zone Bottom": round(zone_bottom, 2), "Entry": round(entry_price, 2),
                "Dist %": round(dist_pct, 2), "Zone Time": str(df.index[leg_in_idx]),
                "_df": df, "_zone_top": zone_top, "_zone_bottom": zone_bottom, "_is_demand": is_demand,
            })
    return results


# ---------------------------------------------------------
# 7. Zoomed Range Box Chart & 8. Scan Execution
# ---------------------------------------------------------
def build_zone_chart(row: dict) -> go.Figure:
    df = row["_df"].copy()
    try:
        z_ts = pd.to_datetime(row["Zone Time"])
        pos = int(df.index.get_indexer([z_ts], method="nearest")[0])
        base_cnt = int(row.get("Base Candles", 1))
        start_i = max(0, pos - 1)
        end_i = min(len(df), pos + base_cnt + 4)
        win = df.iloc[start_i:end_i].copy()
        box_start_idx = 0 if len(win) < 3 else max(0, pos - start_i)
        if len(win) < 3:
            win = df.tail(7).copy()
    except Exception:
        win = df.tail(7).copy()
        box_start_idx = 0

    x_labels = [f"{i+1}:{t.strftime('%H:%M')}" for i, t in enumerate(win.index)]
    x0_label = x_labels[min(box_start_idx, len(x_labels) - 1)]
    x1_label = x_labels[-1]

    z_bot, z_top, is_dem = float(row["_zone_bottom"]), float(row["_zone_top"]), bool(row["_is_demand"])
    fill = "rgba(34, 197, 94, 0.22)" if is_dem else "rgba(239, 68, 68, 0.22)"
    line = "#15803d" if is_dem else "#b91c1c"
    tag = "DEMAND" if is_dem else "SUPPLY"

    fig = go.Figure(data=[go.Candlestick(
        x=x_labels, open=win["Open"], high=win["High"], low=win["Low"], close=win["Close"],
        increasing_line_color="#16a34a", increasing_fillcolor="#22c55e",
        decreasing_line_color="#dc2626", decreasing_fillcolor="#ef4444",
        whiskerwidth=0.4, name=row["Symbol"],
    )])
    fig.add_shape(type="rect", xref="x", yref="y", x0=x0_label, x1=x1_label, y0=z_bot, y1=z_top, fillcolor=fill, line=dict(color=line, width=2.5))
    fig.add_annotation(
        x=x0_label, y=z_top if is_dem else z_bot, text=f"{tag} {z_bot:.1f}-{z_top:.1f}",
        showarrow=False, xanchor="left", yanchor="bottom" if is_dem else "top",
        bgcolor="#ffffff", bordercolor=line, borderwidth=1.2, font=dict(size=12, color=line),
    )

    y_min, y_max = min(float(win["Low"].min()), z_bot), max(float(win["High"].max()), z_top)
    pad = max((y_max - y_min) * 0.08, (z_top - z_bot) * 0.8, 1e-6)

    short_sym = row["Symbol"].replace("NSE:", "")
    short_tf = row["Interval"].replace(" Minutes", "m")
    short_pat = row["Type"].replace("Demand ", "").replace("Supply ", "").strip("()")

    fig.update_xaxes(type="category", rangeslider_visible=False, showgrid=False, tickfont=dict(size=11))
    fig.update_yaxes(range=[y_min - pad, y_max + pad], side="right", showgrid=True, gridcolor="rgba(0,0,0,0.08)", tickfont=dict(size=12))
    fig.update_layout(
        title=dict(text=f"{short_sym} · {short_tf} · {short_pat} (Fresh)", font=dict(size=16, color="#111111"), x=0.02),
        showlegend=False, template="plotly_white", height=460, margin=dict(l=8, r=58, t=48, b=36),
    )
    return fig


if scan_clicked:
    raw_symbols = list(dict.fromkeys([s.strip() for s in symbols_text.split(",") if s.strip()]))
    if not raw_symbols or not selected_intervals or not selected_patterns:
        st.warning("कृपया किमान एक Symbol, Interval आणि Pattern निवडा.")
        st.stop()

    all_results, errors = [], []
    total_tasks = len(raw_symbols) * len(selected_intervals)
    progress = st.progress(0)
    done = 0

    for raw_sym in raw_symbols:
        yf_sym = map_to_yf_symbol(raw_sym)
        for tf_label in selected_intervals:
            df_ohlc, err = fetch_ohlc(yf_sym, tf_label, scan_period_days)
            if err:
                errors.append(err)
            else:
                all_results.extend(scan_zones_for_df(
                    df_ohlc, raw_sym, tf_label, int(max_base_candles), float(base_tol_ratio),
                    float(imp_ratio), float(max_distance_pct), selected_statuses, selected_zone_types,
                    selected_patterns, active_validations, float(one_two_four_mult), bool(continuation_imp_relax)
                ))
            done += 1
            progress.progress(min(done / max(total_tasks, 1), 1.0))

    st.session_state["scan_results"] = all_results
    st.session_state["scan_errors"] = errors

errors = st.session_state.get("scan_errors", [])
all_results = st.session_state.get("scan_results", [])

if errors:
    with st.expander(f"⚠️ Data Warnings ({len(errors)})", expanded=False):
        for e in errors[:100]:
            st.write(e)

if "scan_results" in st.session_state and not all_results:
    st.info("दिलेल्या फिल्टर्सनुसार कोणतेही Fresh Supply/Demand झोन आढळले नाहीत.")
elif all_results:
    cols = ["Symbol", "Interval", "Type", "Status", "Base Candles", "Legout Count", "CMP", "Zone Top", "Zone Bottom", "Entry", "Dist %", "Zone Time"]
    res_df = pd.DataFrame(all_results)[cols].sort_values("Dist %")
    type_counts = res_df["Type"].value_counts().to_dict()
    status_counts = res_df["Status"].value_counts().to_dict()
    st.caption(f"Pattern Breakdown: {type_counts} | Status Breakdown: {status_counts}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Demand (DBR)", type_counts.get("Demand (DBR)", 0))
    m2.metric("Demand (RBR)", type_counts.get("Demand (RBR)", 0))
    m3.metric("Supply (RBD)", type_counts.get("Supply (RBD)", 0))
    m4.metric("Supply (DBD)", type_counts.get("Supply (DBD)", 0))

    st.success(f"{len(res_df)} Fresh झोन सापडले.")
    st.dataframe(res_df, use_container_width=True)
    st.download_button("⬇️ Download CSV", data=res_df.to_csv(index=False).encode("utf-8"), file_name="fresh_supply_demand_zones.csv", mime="text/csv")

    if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)


if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)

if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)
if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)

if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)

        if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)

if include_chart:
        st.subheader("📈 Zone Chart Preview")
        opts = [f"{r['Symbol']} | {r['Interval']} | {r['Type']} ({r['Dist %']}%)" for r in all_results]
        idx = st.selectbox("चार्ट पाहण्यासाठी झोन निवडा:", range(len(opts)), format_func=lambda i: opts[i], key="chart_zone_idx")
        fig = build_zone_chart(all_results[idx])
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)


    if include_chart:
        st.subheader("📜 एकाखाली एक Zone Slides (Vertical Scroll)")
        p_col1, p_col2 = st.columns([1, 2])
        per_page = p_col1.selectbox("प्रती पान चार्ट्स", [10, 20, 30, 50, 100], index=1, key="slides_per_page")
        total_pages = max(1, (len(all_results) + per_page - 1) // per_page)
        page_no = p_col2.number_input("पान क्रमांक", min_value=1, max_value=total_pages, value=1, step=1, key="slides_page_no")

        start_idx = (int(page_no) - 1) * int(per_page)
        end_idx = min(len(all_results), start_idx + int(per_page))
        st.caption(f"दाखवत आहोत: {start_idx + 1} ते {end_idx} / एकूण {len(all_results)} Fresh झोन")

        for i in range(start_idx, end_idx):
            r = all_results[i]
            risk = max(abs(float(r["_zone_top"]) - float(r["_zone_bottom"])), 1e-6)
            if r["_is_demand"]:
                entry = float(r["_zone_top"])
                sl = float(r["_zone_bottom"])
                target = entry + 2.0 * risk
            else:
                entry = float(r["_zone_bottom"])
                sl = float(r["_zone_top"])
                target = entry - 2.0 * risk

            with st.container(border=True):
                st.markdown(
                    f"**{i + 1}. {r['Symbol']}** · `{r['Interval']}` · **{r['Type']}** · Dist: `{r['Dist %']}%`  \n"
                    f"Entry: `₹{entry:.2f}` | SL: `₹{sl:.2f}` | Target (1:2): `₹{target:.2f}`"
                )
                fig = build_zone_chart(r)
                try:
                    st.plotly_chart(fig, width="stretch", key=f"slide_chart_{i}")
                except TypeError:
                    st.plotly_chart(fig, use_container_width=True, key=f"slide_chart_{i}")
