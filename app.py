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

st.title("🏛️ Institutional Supply & Demand Zone Scanner")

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

with st.form("scanner_form", clear_on_submit=False):
    symbols_text = st.text_input("You can edit these symbols if needed (comma-separated):", key="symbols_input_box")
    max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=4, value=3, step=1)
    max_distance_pct = st.number_input("Current price to zone entry price distance in %", min_value=0.1, max_value=100.0, value=40.0, step=1.0)

    with st.expander("Select Time Intervals", expanded=True):
        selected_intervals = checkbox_group_with_select_all(list(TIMEFRAME_CONFIG.keys()), "tf", ["15 Minutes", "60 Minutes"])

    with st.expander("Select Zone Types & Patterns (DBR, RBR, RBD, DBD)", expanded=False):
        selected_zone_types = checkbox_group_with_select_all(["Scan Demand", "Scan Supply"], "ztype", ["Scan Demand", "Scan Supply"])
        selected_patterns = checkbox_group_with_select_all(ALL_PATTERNS, "pat", ALL_PATTERNS)

    with st.expander("Select Validation Types", expanded=False):
        selected_validations = checkbox_group_with_select_all(VALIDATION_OPTIONS, "val", [])

    q1, q2, q3 = st.columns(3)
    quick_white_area = q1.checkbox("White Area Validation", value=False)
    quick_tr_atr = q2.checkbox("TR > ATR Validation", value=False)
    quick_124 = q3.checkbox("1-2-4 Validation", value=False)

    scan_period_days = st.slider("Select Scan period days", min_value=5, max_value=730, value=180, step=5)
    include_chart = st.checkbox("Include chart", value=True)

    with st.expander("⚙️ Boring High-Low & Leg-Out Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        base_tol_ratio = c1.slider("Boring High-Low / Leg-In (<=0.50)", 0.20, 0.75, 0.50, 0.05)
        leg_out_min_mult = c2.slider("Min Leg-Out / Leg-In Range", 1.05, 2.50, 1.15, 0.05)
        one_two_four_mult = c3.slider("1-2-4 Multiplier", 1.5, 6.0, 2.5, 0.5)

    scan_submitted = st.form_submit_button("🔍 Scan Now", use_container_width=True)

active_validations = list(selected_validations)
if quick_white_area and "Check White Area in Zone" not in active_validations:
    active_validations.append("Check White Area in Zone")
if quick_tr_atr and "Include TR > ATR" not in active_validations:
    active_validations.append("Include TR > ATR")
if quick_124 and "Include one two ka four check" not in active_validations:
    active_validations.append("Include one two ka four check")
def _clean_ohlc(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(cols):
        return pd.DataFrame()
    df = df[cols].dropna()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=300)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    eff_days = min(days, cfg["max_days"])
    try:
        raw = yf.download(yf_symbol, period=f"{eff_days}d", interval=cfg["yf_interval"], progress=False, auto_adjust=False, threads=False)
        df = _clean_ohlc(raw)
        if df.empty and cfg["fallback_interval"]:
            raw_fb = yf.download(yf_symbol, period=f"{min(days, 59)}d", interval=cfg["fallback_interval"], progress=False, auto_adjust=False, threads=False)
            df = _clean_ohlc(raw_fb)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा मिळाला नाही"
        if cfg["resample_rule"]:
            agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
            if "Volume" in df.columns:
                agg["Volume"] = "sum"
            df = df.resample(cfg["resample_rule"]).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
        return (df, None) if not df.empty else (pd.DataFrame(), f"{yf_symbol} ({interval_label}): Resample रिकामा")
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol} ({interval_label}): {exc}"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Range"] = df["High"] - df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14, min_periods=1).mean()
    return df


def is_strictly_fresh(df: pd.DataFrame, out_end: int, is_demand: bool, proximal: float) -> bool:
    if out_end + 1 >= len(df):
        return True
    future = df.iloc[out_end + 1 :]
    return bool(future["Low"].min() > proximal) if is_demand else bool(future["High"].max() < proximal)


def scan_zones_for_df(
    df: pd.DataFrame, display_symbol: str, interval_label: str,
    max_bases: int, base_tol: float, leg_out_min_mult: float,
    dist_limit_pct: float, allowed_types: list, allowed_patterns: list,
    validations: list, one_two_four_mult: float,
):
    results = []
    if len(df) < max_bases + 8:
        return results
    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)
    only_1_leg = "Include 1 legout only" in val_set
    only_3_leg = "Include 3 legout only" in val_set
    spans = [1] if only_1_leg and not only_3_leg else ([3] if only_3_leg and not only_1_leg else [3, 1])

    for span in spans:
        for i in range(1, len(df) - max_bases - span):
            leg_in = df.iloc[i]
            leg_in_rng = float(leg_in["Range"])
            if leg_in_rng <= 0:
                continue
            leg_in_bull = float(leg_in["Close"]) >= float(leg_in["Open"])

            for b_count in range(1, max_bases + 1):
                b_start, b_end = i + 1, i + 1 + b_count
                out_end = b_end + span - 1
                if out_end >= len(df):
                    continue
                base_slice = df.iloc[b_start:b_end]
                # Boring High-Low <= base_tol * Leg-In Range (बॉडी मोठी असली तरी चालते)
                if (base_slice["Range"] > leg_in_rng * base_tol).any():
                    continue
                # बेस कॅन्डल एकाच लेव्हलच्या कक्षेत राहतात का ते तपासा
                base_span_rng = float(base_slice["High"].max() - base_slice["Low"].min())
                if base_span_rng > leg_in_rng * max(base_tol * 1.35, 0.65):
                    continue

                out_slice = df.iloc[b_end : out_end + 1]
                out_hi, out_lo = float(out_slice["High"].max()), float(out_slice["Low"].min())
                out_rng = out_hi - out_lo
                if out_rng <= leg_in_rng or out_rng < leg_in_rng * leg_out_min_mult:
                    continue

                out_open, out_close = float(out_slice["Open"].iloc[0]), float(out_slice["Close"].iloc[-1])
                if "Include TR > ATR" in val_set and not (float(out_slice["TR"].max()) > float(out_slice["ATR"].max())):
                    continue

                base_hi, base_lo = float(base_slice["High"].max()), float(base_slice["Low"].min())
                if out_close > out_open and out_close >= base_hi:
                    ztype = "Scan Demand"
                    pattern = "Demand (RBR)" if leg_in_bull else "Demand (DBR)"
                    proximal, distal, is_demand = base_hi, min(base_lo, out_lo), True
                elif out_close < out_open and out_close <= base_lo:
                    ztype = "Scan Supply"
                    pattern = "Supply (DBD)" if not leg_in_bull else "Supply (RBD)"
                    proximal, distal, is_demand = base_lo, max(base_hi, out_hi), False
                else:
                    continue

                if ztype not in allowed_types or pattern not in pat_set:
                    continue
                if not is_strictly_fresh(df, out_end, is_demand, proximal):
                    continue

                risk = max(abs(proximal - distal), 1e-6)
                if "Include one two ka four check" in val_set and (out_rng / risk) < one_two_four_mult * 0.35:
                    continue

                dist_pct = abs(current_price - proximal) / current_price * 100.0
                if dist_pct > dist_limit_pct:
                    continue

                results.append({
                    "Symbol": display_symbol, "TF": interval_label,
                    "Type": "Demand" if is_demand else "Supply", "Pattern": pattern,
                    "Status": "Fresh Zone", "Base": b_count,
                    "BaseHL/In": round(base_span_rng / leg_in_rng, 2),
                    "LegOut/In": round(out_rng / leg_in_rng, 2),
                    "Entry": round(proximal, 2), "Distal": round(distal, 2),
                    "Dist %": round(dist_pct, 2),
                    "leg_in_pos": i, "leg_out_pos": out_end,
                    "formed_time": str(df.index[out_end]),
                })
    return results


def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    start_idx = max(0, zone["leg_in_pos"] - 12)
    sub = df.iloc[start_idx:]
    labels = [ts.strftime("%d %b %H:%M") for ts in sub.index]
    x_start, x_end = labels[max(0, zone["leg_in_pos"] - start_idx)], labels[-1]
    is_demand = zone["Type"] == "Demand"
    color = "#16a34a" if is_demand else "#dc2626"
    fill = "rgba(22, 163, 74, 0.18)" if is_demand else "rgba(220, 38, 38, 0.18)"

    fig = go.Figure(data=[go.Candlestick(x=labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"], showlegend=False)])
    fig.add_trace(go.Scatter(x=[x_start, x_end, x_end, x_start, x_start], y=[zone["Entry"], zone["Entry"], zone["Distal"], zone["Distal"], zone["Entry"]], fill="toself", fillcolor=fill, line=dict(width=0), mode="lines", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[x_start, x_end], y=[zone["Entry"], zone["Entry"]], mode="lines", line=dict(color=color, width=2), showlegend=False))
    fig.add_trace(go.Scatter(x=[x_start, x_end], y=[zone["Distal"], zone["Distal"]], mode="lines", line=dict(color=color, width=1.4, dash="dot"), showlegend=False))
    fig.add_annotation(x=x_end, y=zone["Entry"], text=f"Entry ₹{zone['Entry']}", xanchor="left", yanchor="middle", showarrow=False, font=dict(size=10, color="#fff"), bgcolor=color, borderpad=2)
    fig.update_xaxes(type="category", rangeslider_visible=False)
    fig.update_yaxes(side="right")
    fig.update_layout(template="plotly_white", height=430, margin=dict(l=8, r=90, t=34, b=26), title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} [Fresh Zone]")
    return fig


if scan_submitted:
    raw_syms = [s.strip() for s in symbols_text.split(",") if s.strip()]
    all_rows, errors = [], []
    with st.spinner("Scanning strong FRESH zones..."):
        for sym in raw_syms:
            yf_sym = map_to_yf_symbol(sym)
            for tf in selected_intervals:
                df, err = fetch_ohlc(yf_sym, tf, int(scan_period_days))
                if err:
                    errors.append(err)
                    continue
                all_rows.extend(scan_zones_for_df(df, sym, tf, int(max_base_candles), float(base_tol_ratio), float(leg_out_min_mult), float(max_distance_pct), selected_zone_types, selected_patterns, active_validations, float(one_two_four_mult)))
    st.session_state["scan_rows"] = all_rows
    st.session_state["scan_errors"] = errors

for e in st.session_state.get("scan_errors", [])[:5]:
    st.warning(e)

rows = st.session_state.get("scan_rows", [])
st.caption(f"Showing {len(rows)} FRESH zone(s)")
if rows:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k not in ("leg_in_pos", "leg_out_pos")} for r in rows]), use_container_width=True, hide_index=True)
    if include_chart:
        opts = [f"{i}: {r['Symbol']} | {r['TF']} | {r['Pattern']} | x{r['LegOut/In']} | Entry ₹{r['Entry']}" for i, r in enumerate(rows)]
        sel = st.selectbox("Select Zone to Chart", opts)
        chosen = rows[int(sel.split(":", 1)[0])]
        df_c, _ = fetch_ohlc(map_to_yf_symbol(chosen["Symbol"]), chosen["TF"], int(scan_period_days))
        if not df_c.empty:
            st.plotly_chart(build_zone_chart(df_c, chosen), use_container_width=True, config={"displayModeBar": False})
  def _clean_ohlc(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(cols):
        return pd.DataFrame()
    df = df[cols].dropna()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=300)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    eff_days = min(days, cfg["max_days"])
    try:
        raw = yf.download(yf_symbol, period=f"{eff_days}d", interval=cfg["yf_interval"], progress=False, auto_adjust=False, threads=False)
        df = _clean_ohlc(raw)
        if df.empty and cfg["fallback_interval"]:
            raw_fb = yf.download(yf_symbol, period=f"{min(days, 59)}d", interval=cfg["fallback_interval"], progress=False, auto_adjust=False, threads=False)
            df = _clean_ohlc(raw_fb)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा मिळाला नाही"
        if cfg["resample_rule"]:
            agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
            if "Volume" in df.columns:
                agg["Volume"] = "sum"
            df = df.resample(cfg["resample_rule"]).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
        return (df, None) if not df.empty else (pd.DataFrame(), f"{yf_symbol} ({interval_label}): Resample रिकामा")
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol} ({interval_label}): {exc}"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Range"] = df["High"] - df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14, min_periods=1).mean()
    return df


def is_strictly_fresh(df: pd.DataFrame, out_end: int, is_demand: bool, proximal: float) -> bool:
    if out_end + 1 >= len(df):
        return True
    future = df.iloc[out_end + 1 :]
    return bool(future["Low"].min() > proximal) if is_demand else bool(future["High"].max() < proximal)


def scan_zones_for_df(
    df: pd.DataFrame, display_symbol: str, interval_label: str,
    max_bases: int, base_tol: float, leg_out_min_mult: float,
    dist_limit_pct: float, allowed_types: list, allowed_patterns: list,
    validations: list, one_two_four_mult: float,
):
    results = []
    if len(df) < max_bases + 8:
        return results
    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)
    only_1_leg = "Include 1 legout only" in val_set
    only_3_leg = "Include 3 legout only" in val_set
    spans = [1] if only_1_leg and not only_3_leg else ([3] if only_3_leg and not only_1_leg else [3, 1])

    for span in spans:
        for i in range(1, len(df) - max_bases - span):
            leg_in = df.iloc[i]
            leg_in_rng = float(leg_in["Range"])
            if leg_in_rng <= 0:
                continue
            leg_in_bull = float(leg_in["Close"]) >= float(leg_in["Open"])

            for b_count in range(1, max_bases + 1):
                b_start, b_end = i + 1, i + 1 + b_count
                out_end = b_end + span - 1
                if out_end >= len(df):
                    continue
                base_slice = df.iloc[b_start:b_end]
                if (base_slice["Range"] > leg_in_rng * base_tol).any():
                    continue
                base_span_rng = float(base_slice["High"].max() - base_slice["Low"].min())
                if base_span_rng > leg_in_rng * max(base_tol * 1.35, 0.65):
                    continue

                out_slice = df.iloc[b_end : out_end + 1]
                out_hi, out_lo = float(out_slice["High"].max()), float(out_slice["Low"].min())
                out_rng = out_hi - out_lo
                if out_rng <= leg_in_rng or out_rng < leg_in_rng * leg_out_min_mult:
                    continue

                out_open, out_close = float(out_slice["Open"].iloc[0]), float(out_slice["Close"].iloc[-1])
                if "Include TR > ATR" in val_set and not (float(out_slice["TR"].max()) > float(out_slice["ATR"].max())):
                    continue

                base_hi, base_lo = float(base_slice["High"].max()), float(base_slice["Low"].min())
                if out_close > out_open and out_close >= base_hi:
                    ztype = "Scan Demand"
                    pattern = "Demand (RBR)" if leg_in_bull else "Demand (DBR)"
                    proximal, distal, is_demand = base_hi, min(base_lo, out_lo), True
                elif out_close < out_open and out_close <= base_lo:
                    ztype = "Scan Supply"
                    pattern = "Supply (DBD)" if not leg_in_bull else "Supply (RBD)"
                    proximal, distal, is_demand = base_lo, max(base_hi, out_hi), False
                else:
                    continue

                if ztype not in allowed_types or pattern not in pat_set:
                    continue
                if not is_strictly_fresh(df, out_end, is_demand, proximal):
                    continue

                risk = max(abs(proximal - distal), 1e-6)
                if "Include one two ka four check" in val_set and (out_rng / risk) < one_two_four_mult * 0.35:
                    continue

                dist_pct = abs(current_price - proximal) / current_price * 100.0
                if dist_pct > dist_limit_pct:
                    continue

                results.append({
                    "Symbol": display_symbol, "TF": interval_label,
                    "Type": "Demand" if is_demand else "Supply", "Pattern": pattern,
                    "Status": "Fresh Zone", "Base": b_count,
                    "BaseHL/In": round(base_span_rng / leg_in_rng, 2),
                    "LegOut/In": round(out_rng / leg_in_rng, 2),
                    "Entry": round(proximal, 2), "Distal": round(distal, 2),
                    "Dist %": round(dist_pct, 2),
                    "leg_in_pos": i, "leg_out_pos": out_end,
                    "formed_time": str(df.index[out_end]),
                })
    return results


def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    start_idx = max(0, zone["leg_in_pos"] - 12)
    sub = df.iloc[start_idx:]
    labels = [ts.strftime("%d %b %H:%M") for ts in sub.index]
    x_start, x_end = labels[max(0, zone["leg_in_pos"] - start_idx)], labels[-1]
    is_demand = zone["Type"] == "Demand"
    color = "#16a34a" if is_demand else "#dc2626"
    fill = "rgba(22, 163, 74, 0.18)" if is_demand else "rgba(220, 38, 38, 0.18)"

    fig = go.Figure(data=[go.Candlestick(x=labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"], showlegend=False)])
    fig.add_trace(go.Scatter(x=[x_start, x_end, x_end, x_start, x_start], y=[zone["Entry"], zone["Entry"], zone["Distal"], zone["Distal"], zone["Entry"]], fill="toself", fillcolor=fill, line=dict(width=0), mode="lines", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[x_start, x_end], y=[zone["Entry"], zone["Entry"]], mode="lines", line=dict(color=color, width=2), showlegend=False))
    fig.add_trace(go.Scatter(x=[x_start, x_end], y=[zone["Distal"], zone["Distal"]], mode="lines", line=dict(color=color, width=1.4, dash="dot"), showlegend=False))
    fig.add_annotation(x=x_end, y=zone["Entry"], text=f"Entry ₹{zone['Entry']}", xanchor="left", yanchor="middle", showarrow=False, font=dict(size=10, color="#fff"), bgcolor=color, borderpad=2)
    fig.update_xaxes(type="category", rangeslider_visible=False)
    fig.update_yaxes(side="right")
    fig.update_layout(template="plotly_white", height=430, margin=dict(l=8, r=90, t=34, b=26), title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} [Fresh Zone]")
    return fig


if scan_submitted:
    raw_syms = [s.strip() for s in symbols_text.split(",") if s.strip()]
    all_rows, errors = [], []
    with st.spinner("Scanning strong FRESH zones..."):
        for sym in raw_syms:
            yf_sym = map_to_yf_symbol(sym)
            for tf in selected_intervals:
                df, err = fetch_ohlc(yf_sym, tf, int(scan_period_days))
                if err:
                    errors.append(err)
                    continue
                all_rows.extend(scan_zones_for_df(df, sym, tf, int(max_base_candles), float(base_tol_ratio), float(leg_out_min_mult), float(max_distance_pct), selected_zone_types, selected_patterns, active_validations, float(one_two_four_mult)))
    st.session_state["scan_rows"] = all_rows
    st.session_state["scan_errors"] = errors

for e in st.session_state.get("scan_errors", [])[:5]:
    st.warning(e)

rows = st.session_state.get("scan_rows", [])
st.caption(f"Showing {len(rows)} FRESH zone(s)")
if rows:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k not in ("leg_in_pos", "leg_out_pos")} for r in rows]), use_container_width=True, hide_index=True)
    if include_chart:
        opts = [f"{i}: {r['Symbol']} | {r['TF']} | {r['Pattern']} | x{r['LegOut/In']} | Entry ₹{r['Entry']}" for i, r in enumerate(rows)]
        sel = st.selectbox("Select Zone to Chart", opts)
        chosen = rows[int(sel.split(":", 1)[0])]
        df_c, _ = fetch_ohlc(map_to_yf_symbol(chosen["Symbol"]), chosen["TF"], int(scan_period_days))
        if not df_c.empty:
            st.plotly_chart(build_zone_chart(df_c, chosen), use_container_width=True, config={"displayModeBar": False})
