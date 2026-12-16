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
# 2. प्रीसेट सिंबल याद्या आणि टाइम फ्रेम्स (3m, 5m, 10m, 15m, 30m, 60m, 120m)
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
    "Custom Symbol": (
        "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS"
    ),
    "Nifty 50": SYMBOLS_50,
    "Nifty Next 50": SYMBOLS_NEXT_50,
    "Nifty 100": SYMBOLS_100,
    "250 Stocks List": SYMBOLS_250,
}



    "Custom Symbol": (
        "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS"
    ),
    "Nifty 50": SYMBOLS_50,
    "Nifty Next 50": SYMBOLS_NEXT_50,
    "Nifty 100": SYMBOLS_100,
    "250 Stocks List": SYMBOLS_250,
}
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
script_type = st.radio(
    "Select Script Type",
    list(PRESET_SYMBOLS.keys()),
    horizontal=True
)

if st.session_state.get("last_script_type") != script_type:
    st.session_state["last_script_type"] = script_type
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

if "symbols_input_box" not in st.session_state:
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

symbols_text = st.text_input(
    "You can edit these symbols if needed (comma-separated):",
    key="symbols_input_box"
)

if st.session_state.get("last_script_type") != script_type:
    st.session_state["last_script_type"] = script_type
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

if "symbols_input_box" not in st.session_state:
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

symbols_text = st.text_input(
    "You can edit these symbols if needed (comma-separated):",
    key="symbols_input_box"
)

max_base_candles = st.number_input(
    "Select max_base_candles",
    min_value=1,
    max_value=6,
    value=2,
    step=1
)

max_distance_pct = st.number_input(
    "Current price to zone entry price distance in %",
    min_value=0.1,
    max_value=100.0,
    value=15.0,
    step=0.5
)

with st.expander("Select Time Intervals", expanded=True):
    st.caption("Choose the time intervals you want to scan (3m, 5m, 10m, 15m, 30m, 60m, 120m):")
    selected_intervals = checkbox_group_with_select_all(
        list(TIMEFRAME_CONFIG.keys()),
        key_prefix="tf",
        default_selected=["15 Minutes", "60 Minutes"]
    )

with st.expander("Select Zone Statuses", expanded=False):
    st.caption("Choose the zone statuses you want to scan:")
    selected_statuses = checkbox_group_with_select_all(
        ["Fresh Zone", "Target Zone", "Stoploss Zone", "Tested Zone"],
        key_prefix="status",
        default_selected=["Fresh Zone", "Target Zone"]
    )

with st.expander("Select Zone Types", expanded=False):
    st.caption("Choose the zone types you want to scan:")
    selected_zone_types = checkbox_group_with_select_all(
        ["Scan Demand", "Scan Supply"],
        key_prefix="ztype",
        default_selected=["Scan Demand", "Scan Supply"]
    )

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

with st.expander("Select Validation Types", expanded=False):
    selected_validations = checkbox_group_with_select_all(
        VALIDATION_OPTIONS,
        key_prefix="val",
        default_selected=[]
    )

st.markdown("**Quick Rule Checkboxes:**")
q1, q2, q3 = st.columns(3)
quick_white_area = q1.checkbox(
    "White Area Validation",
    value=st.session_state.get("val_Check White Area in Zone", False)
)
quick_tr_atr = q2.checkbox(
    "TR > ATR Validation",
    value=st.session_state.get("val_Include TR > ATR", False)
)
quick_124 = q3.checkbox(
    "1-2-4 Validation",
    value=st.session_state.get("val_Include one two ka four check", False)
)

if quick_white_area and "Check White Area in Zone" not in selected_validations:
    selected_validations.append("Check White Area in Zone")
if quick_tr_atr and "Include TR > ATR" not in selected_validations:
    selected_validations.append("Include TR > ATR")
if quick_124 and "Include one two ka four check" not in selected_validations:
    selected_validations.append("Include one two ka four check")

scan_period_days = st.slider(
    "Select Scan period days",
    min_value=5,
    max_value=730,
    value=120,
    step=5
)

include_chart = st.checkbox("Include chart", value=True)

with st.expander("⚙️ Candle Body, ATR & 1-2-4 Parameters", expanded=False):
    c1, c2, c3 = st.columns(3)
    base_tol_ratio = c1.slider("बेस कॅन्डल कमाल रेंज (Leg-in च्या तुलनेत BASE_TOL)", 0.2, 0.9, 0.65, 0.05)
    imp_ratio = c2.slider("Leg-In व Leg-Out किमान बॉडी % (IMP_RATIO)", 0.35, 0.90, 0.45, 0.05)
    one_two_four_mult = c3.slider("1-2-4 विस्तार गुणांक (Impulse / Base)", 1.5, 6.0, 3.0, 0.5)

scan_clicked = st.button("🔍 Scan Now")


# ---------------------------------------------------------
# 4. डेटा लोडिंग आणि Resampling (3m, 5m, 10m, 15m, 30m, 60m, 120m)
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
    agg_dict = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in df.columns:
        agg_dict["Volume"] = "sum"
    return df.resample(rule).agg(agg_dict).dropna(subset=["Open", "High", "Low", "Close"])


@st.cache_data(ttl=300)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    yf_int = cfg["yf_interval"]
    resample_rule = cfg["resample_rule"]
    effective_days = min(days, cfg["max_days"])
    period_str = f"{effective_days}d"

    try:
        raw = yf.download(
            yf_symbol,
            period=period_str,
            interval=yf_int,
            progress=False,
            auto_adjust=False,
            threads=False
        )
        df = _clean_ohlc(raw)

        if df.empty and cfg["fallback_interval"]:
            fallback_period = f"{min(days, 59)}d"
            raw_fb = yf.download(
                yf_symbol,
                period=fallback_period,
                interval=cfg["fallback_interval"],
                progress=False,
                auto_adjust=False,
                threads=False
            )
            df = _clean_ohlc(raw_fb)

        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा मिळाला नाही"

        if resample_rule:
            df = _resample_ohlc(df, resample_rule)

        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): Resample नंतर डेटा रिकामा"

        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol} ({interval_label}): {exc}"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Range"] = df["High"] - df["Low"]
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["Body_Pct"] = np.where(df["Range"] > 0, df["Body"] / df["Range"], 0.0)
    df["Bullish"] = df["Close"] > df["Open"]
    df["Bearish"] = df["Close"] < df["Open"]
    df["Avg_Range_20"] = df["Range"].rolling(20, min_periods=1).mean().shift(1).fillna(df["Range"])

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14, min_periods=1).mean()
    df["TR_GT_ATR"] = df["TR"] > df["ATR"]
    return df


# ---------------------------------------------------------
# 5. कॅन्डलस्टिक व Validation नियम
# ---------------------------------------------------------
def is_bullish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float) -> bool:
    rng = float(row["Range"])
    body = float(row["Close"] - row["Open"])
    if rng <= 0 or body <= 0:
        return False
    if (body / rng) < imp_ratio:
        return False
    if rng < avg_range:
        return False
    return True


def is_bearish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float) -> bool:
    rng = float(row["Range"])
    body = float(row["Open"] - row["Close"])
    if rng <= 0 or body <= 0:
        return False
    if (body / rng) < imp_ratio:
        return False
    if rng < avg_range:
        return False
    return True


def validate_one_two_ka_four(
    is_demand: bool,
    leg_out: pd.Series,
    base_slice: pd.DataFrame,
    risk: float,
    mult_target: float = 3.0
) -> bool:
    base_unit = max(float(base_slice["Range"].mean()), risk, 1e-9)
    legout_2x_ok = float(leg_out["Range"]) >= (1.5 * base_unit)

    if is_demand:
        zone_top = float(base_slice["High"].max())
        impulse_move = float(leg_out["Close"]) - zone_top
    else:
        zone_bottom = float(base_slice["Low"].min())
        impulse_move = zone_bottom - float(leg_out["Close"])

    legout_4x_ok = impulse_move >= (mult_target * base_unit)
    return bool(legout_2x_ok and legout_4x_ok)


def validate_white_area(
    is_demand: bool,
    leg_in: pd.Series,
    base_slice: pd.DataFrame,
    leg_out: pd.Series
) -> bool:
    if is_demand:
        clear_breakout = float(leg_out["Close"]) > max(float(leg_in["High"]), float(base_slice["High"].max()))
        clean_base = float(base_slice["Body"].sum()) <= (float(base_slice["Range"].sum()) * 0.70)
        return bool(clear_breakout and clean_base)
    else:
        clear_breakdown = float(leg_out["Close"]) < min(float(leg_in["Low"]), float(base_slice["Low"].min()))
        clean_base = float(base_slice["Body"].sum()) <= (float(base_slice["Range"].sum()) * 0.70)
        return bool(clear_breakdown and clean_base)


def validate_tr_gt_atr(
    leg_in: pd.Series,
    base_slice: pd.DataFrame,
    leg_out: pd.Series
) -> tuple[bool, bool, bool]:
    legin_tr_ok = bool(leg_in["TR"] > leg_in["ATR"])
    legout_tr_ok = bool(leg_out["TR"] > leg_out["ATR"])
    all_tr_ok = bool(legout_tr_ok and (legin_tr_ok or float(base_slice["TR"].max()) > float(base_slice["ATR"].max())))
    return legin_tr_ok, legout_tr_ok, all_tr_ok


# ---------------------------------------------------------
# 6. सप्लाई / डिमांड झोन स्कॅनर
# ---------------------------------------------------------
def scan_zones_for_df(
    df: pd.DataFrame,
    display_symbol: str,
    interval_label: str,
    max_bases: int,
    base_tol: float,
    imp_ratio: float,
    dist_limit_pct: float,
    allowed_statuses: list,
    allowed_types: list,
    validations: list,
    one_two_four_mult: float
):
    results = []
    if len(df) < max_bases + 10:
        return results

    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    for leg_in_idx in range(2, len(df) - 2):
        leg_in = df.iloc[leg_in_idx]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        avg_rng = float(leg_in["Avg_Range_20"])
        leg_in_bull = is_bullish_impulse_candle(leg_in, avg_rng, imp_ratio)
        leg_in_bear = is_bearish_impulse_candle(leg_in, avg_rng, imp_ratio)
        if not (leg_in_bull or leg_in_bear):
            continue

        behind_legin = df.iloc[leg_in_idx - 1]

        for b_count in range(1, max_bases + 1):
            leg_out_idx = leg_in_idx + 1 + b_count
            if leg_out_idx >= len(df):
                break

            base_slice = df.iloc[leg_in_idx + 1:leg_out_idx]
            leg_out = df.iloc[leg_out_idx]
            leg_out_rng = float(leg_out["Range"])

            if leg_out_rng <= leg_in_rng:
                continue

            valid_base = True
            for _, b_row in base_slice.iterrows():
                b_rng = float(b_row["Range"])
                if b_rng <= 0 or b_rng > (leg_in_rng * base_tol):
                    valid_base = False
                    break
            if not valid_base:
                continue

            leg_out_bull = is_bullish_impulse_candle(leg_out, avg_rng, imp_ratio)
            leg_out_bear = is_bearish_impulse_candle(leg_out, avg_rng, imp_ratio)
            if not (leg_out_bull or leg_out_bear):
                continue

            future_df = df.iloc[leg_out_idx + 1:]
            is_demand = bool(leg_out_bull)

            if is_demand and "Scan Demand" not in allowed_types:
                continue
            if (not is_demand) and "Scan Supply" not in allowed_types:
                continue

            if is_demand:
                pattern = "RBR" if leg_in_bull else "DBR"
                proximal = float(base_slice["High"].max())
                distal = min(float(base_slice["Low"].min()), float(leg_in["Low"]))
                risk = proximal - distal
                if risk <= 0:
                    continue
                target_price = proximal + 2.0 * risk

                if future_df.empty:
                    z_status = "Fresh Zone"
                elif (future_df["Low"] <= distal).any():
                    z_status = "Stoploss Zone"
                elif (future_df["Low"] <= proximal).any():
                    touch_pos = np.where(future_df["Low"].values <= proximal)[0][0]
                    after_touch = future_df.iloc[touch_pos:]
                    z_status = "Target Zone" if (after_touch["High"] >= target_price).any() else "Tested Zone"
                else:
                    z_status = "Fresh Zone"
            else:
                pattern = "DBD" if leg_in_bear else "RBD"
                proximal = float(base_slice["Low"].min())
                distal = max(float(base_slice["High"].max()), float(leg_in["High"]))
                risk = distal - proximal
                if risk <= 0:
                    continue
                target_price = proximal - 2.0 * risk

                if future_df.empty:
                    z_status = "Fresh Zone"
                elif (future_df["High"] >= distal).any():
                    z_status = "Stoploss Zone"
                elif (future_df["High"] >= proximal).any():
                    touch_pos = np.where(future_df["High"].values >= proximal)[0][0]
                    after_touch = future_df.iloc[touch_pos:]
                    z_status = "Target Zone" if (after_touch["Low"] <= target_price).any() else "Tested Zone"
                else:
                    z_status = "Fresh Zone"

            if z_status not in allowed_statuses:
                continue

            dist_pct = abs(current_price - proximal) / current_price * 100.0
            if dist_pct > dist_limit_pct:
                continue

            is_white_area = validate_white_area(is_demand, leg_in, base_slice, leg_out)
            legin_tr_check, legout_tr_check, tr_gt_atr_ok = validate_tr_gt_atr(leg_in, base_slice, leg_out)
            one_two_four_ok = validate_one_two_ka_four(is_demand, leg_out, base_slice, risk, one_two_four_mult)

            if is_demand:
                is_wick_in_legin = bool(leg_in["Low"] < min(leg_in["Open"], leg_in["Close"]))
                candle_behind_covered = bool(behind_legin["High"] >= proximal)
                legout_covered = bool((future_df["Low"] <= leg_out["Close"]).any()) if not future_df.empty else False
            else:
                is_wick_in_legin = bool(leg_in["High"] > max(leg_in["Open"], leg_in["Close"]))
                candle_behind_covered = bool(behind_legin["Low"] <= proximal)
                legout_covered = bool((future_df["High"] >= leg_out["Close"]).any()) if not future_df.empty else False

            legout_formation = bool(leg_out["Body_Pct"] >= imp_ratio)

            consec_legouts = 1
            for k in range(leg_out_idx + 1, min(leg_out_idx + 4, len(df))):
                nxt = df.iloc[k]
                if (is_demand and nxt["Bullish"] and nxt["Body_Pct"] >= imp_ratio) or (
                    (not is_demand) and nxt["Bearish"] and nxt["Body_Pct"] >= imp_ratio
                ):
                    consec_legouts += 1
                else:
                    break

            time_valid = bool(b_count <= max_bases)
            if "Check Candle Behind Legin Covered" in validations and not candle_behind_covered:
                continue
            if "Check White Area in Zone" in validations and not is_white_area:
                continue
            if "Check Legout formation" in validations and not legout_formation:
                continue
            if "Check wick in legin" in validations and not is_wick_in_legin:
                continue
            if "Include time validation" in validations and not time_valid:
                continue
            if "Include TR > ATR" in validations and not tr_gt_atr_ok:
                continue
            if "Include 1 legout only" in validations and consec_legouts != 1:
                continue
            if "Include 3 legout only" in validations and consec_legouts != 3:
                continue
            if "Include legout covered check" in validations and legout_covered:
                continue
            if "Include one two ka four check" in validations and not one_two_four_ok:
                continue

            results.append({
                "Symbol": display_symbol,
                "Interval": interval_label,
                "Type": "Demand" if is_demand else "Supply",
                "Pattern": pattern,
                "zoneStatus": z_status,
                "BaseCount": b_count,
                "Entry": round(proximal, 2),
                "Stoploss": round(distal, 2),
                "Target": round(target_price, 2),
                "CMP": round(current_price, 2),
                "Distance%": round(dist_pct, 2),
                "baseStart": base_slice.index[0],
                "baseEnd": base_slice.index[-1],
                "legoutDate": str(leg_out.name),
                "isWhiteArea": is_white_area,
                "isWickInLegin": is_wick_in_legin,
                "leginTrCheck": legin_tr_check,
                "legoutTrCheck": legout_tr_check,
                "isOneTwoFour": one_two_four_ok,
                "isLegoutCovered": legout_covered,
                "df_ref": df,
            })

    return results


# ---------------------------------------------------------
# 7. चार्ट रेंडरर (Tight Zoom + Exact Rectangle on Boring Candles)
# ---------------------------------------------------------
def render_zone_chart(zone_info: dict):
    df = zone_info["df_ref"]
    base_start_ts = zone_info["baseStart"]
    base_end_ts = zone_info.get("baseEnd", zone_info["baseStart"])

    base_start_pos = df.index.get_loc(base_start_ts)
    base_end_pos = df.index.get_loc(base_end_ts)

    start_slice = max(0, base_start_pos - 3)
    end_slice = min(len(df), base_end_pos + 7)
    plot_df = df.iloc[start_slice:end_slice].copy()

    if plot_df.empty:
        return

    plot_df = plot_df.reset_index()
    time_col = plot_df.columns[0]
    fmt = "%d-%b %H:%M"
    tick_labels = (
        plot_df[time_col].dt.strftime(fmt)
        if hasattr(plot_df[time_col], "dt")
        else plot_df[time_col].astype(str)
    )

    rel_base_start = base_start_pos - start_slice
    rel_base_end = base_end_pos - start_slice

    x_vals = list(range(len(plot_df)))

    fig = go.Figure(data=[go.Candlestick(
        x=x_vals,
        open=plot_df["Open"],
        high=plot_df["High"],
        low=plot_df["Low"],
        close=plot_df["Close"],
        increasing_line_color="#00897b",
        increasing_fillcolor="#26a69a",
        decreasing_line_color="#d32f2f",
        decreasing_fillcolor="#ef5350",
        name=zone_info["Symbol"]
    )])

    is_demand = zone_info["Type"] == "Demand"
    y0 = zone_info["Stoploss"] if is_demand else zone_info["Entry"]
    y1 = zone_info["Entry"] if is_demand else zone_info["Stoploss"]
    fill_col = "rgba(38, 166, 154, 0.30)" if is_demand else "rgba(239, 83, 80, 0.30)"
    border_col = "#004d40" if is_demand else "#b71c1c"

    fig.add_shape(
        type="rect",
        x0=rel_base_start - 0.45,
        x1=rel_base_end + 0.45,
        y0=y0,
        y1=y1,
        fillcolor=fill_col,
        line=dict(color=border_col, width=2.5),
        layer="above"
    )

    fig.add_shape(
        type="line",
        x0=rel_base_start - 0.45,
        x1=x_vals[-1],
        y0=zone_info["Target"],
        y1=zone_info["Target"],
        line=dict(color="#1b5e20" if is_demand else "#b71c1c", width=2, dash="dash")
    )

    price_min = min(float(plot_df["Low"].min()), float(y0), float(zone_info["Target"]))
    price_max = max(float(plot_df["High"].max()), float(y1), float(zone_info["Target"]))
    pad = max((price_max - price_min) * 0.08, 0.5)

    header_text = (
        f"<b>{zone_info['Symbol']} | {zone_info['Interval']} | {zone_info['Pattern']} ({zone_info['Type']})</b><br>"
        f"Status: {zone_info['zoneStatus']} | BaseCount: {zone_info['BaseCount']} | Legout: {zone_info['legoutDate']}<br>"
        f"WhiteArea: {zone_info['isWhiteArea']} | 1-2-4: {zone_info['isOneTwoFour']} | WickInLegin: {zone_info['isWickInLegin']}<br>"
        f"LeginTR: {zone_info['leginTrCheck']} | LegoutTR: {zone_info['legoutTrCheck']} | LegoutCovered: {zone_info['isLegoutCovered']}"
    )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.0,
        y=1.22,
        text=header_text,
        showarrow=False,
        align="left",
        font=dict(color="#111111", size=11),
        bgcolor="#f8f9fa",
        bordercolor="#ced4da",
        borderwidth=1,
        borderpad=5
    )

    fig.update_layout(
        height=640,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis_rangeslider_visible=False,
        xaxis=dict(
            tickmode="array",
            tickvals=x_vals,
            ticktext=tick_labels,
            showgrid=True,
            gridcolor="#eeeeee",
            tickangle=-45
        ),
        yaxis=dict(
            title="Price",
            range=[price_min - pad, price_max + pad],
            gridcolor="#eeeeee"
        ),
        margin=dict(l=5, r=5, t=130, b=20),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# 8. Scan Execution
# ---------------------------------------------------------
if scan_clicked:
    raw_symbols = [s.strip() for s in symbols_text.split(",") if s.strip()]
    if not raw_symbols or not selected_intervals or not selected_statuses or not selected_zone_types:
        st.warning("⚠️ कृपया किमान एक सिंबल, टाइम इंटरवल, झोन स्टेटस आणि झोन टाइप निवडा.")
    else:
        all_zones = []
        fetch_errors = []
        loaded_candles_info = []
        progress = st.progress(0)
        status_box = st.empty()
        total_tasks = len(raw_symbols) * len(selected_intervals)
        done = 0

        for raw_sym in raw_symbols:
            yf_sym = map_to_yf_symbol(raw_sym)
            for tf in selected_intervals:
                status_box.info(f"⏳ स्कॅन सुरू आहे: {raw_sym} ({yf_sym}) — {tf}...")
                df_data, err_msg = fetch_ohlc(yf_sym, tf, scan_period_days)
                if err_msg:
                    fetch_errors.append(err_msg)
                if not df_data.empty:
                    loaded_candles_info.append(f"{raw_sym} [{tf}]: {len(df_data)} candles")
                    found = scan_zones_for_df(
                        df=df_data,
                        display_symbol=raw_sym,
                        interval_label=tf,
                        max_bases=int(max_base_candles),
                        base_tol=base_tol_ratio,
                        imp_ratio=imp_ratio,
                        dist_limit_pct=float(max_distance_pct),
                        allowed_statuses=selected_statuses,
                        allowed_types=selected_zone_types,
                        validations=selected_validations,
                        one_two_four_mult=float(one_two_four_mult),
                    )
                    all_zones.extend(found)
                done += 1
                progress.progress(min(done / total_tasks, 1.0))

        progress.empty()
        status_box.empty()

        if loaded_candles_info:
            st.caption("डेटा लोड झाला: " + " | ".join(loaded_candles_info[:12]))

        if fetch_errors:
            with st.expander("⚠️ काही सिंबल्सचा डेटा मिळण्यात आलेल्या अडचणी (Debug)", expanded=(len(all_zones) == 0)):
                for e in fetch_errors[:15]:
                    st.write("•", e)

        if not all_zones:
            st.info(
                "ℹ️ स्कॅन पूर्ण झाले, परंतु निवडलेल्या फिल्टर्सनुसार कोणताही झोन सापडला नाही. "
                "`Distance %` वाढवून, `Zone Statuses` मध्ये अधिक स्टेटस निवडून किंवा `Validation Types` कमी करून पुन्हा `Scan Now` दाबा."
            )
        else:
            st.success(f"✅ एकूण {len(all_zones)} झोन्स सापडले!")
            table_cols = [
                "Symbol", "Interval", "Type", "Pattern", "zoneStatus", "BaseCount",
                "Entry", "Stoploss", "Target", "CMP", "Distance%",
                "isWhiteArea", "isOneTwoFour", "leginTrCheck", "legoutTrCheck", "legoutDate"
            ]
            st.dataframe(pd.DataFrame(all_zones)[table_cols].iloc[::-1], use_container_width=True)

            if include_chart:
                st.subheader("📊 Scanned Zone Charts")
                for z in reversed(all_zones[-20:]):
                    render_zone_chart(z)
            
