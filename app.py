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

st.title("🏛️ Ravi R. Kumar S&D Scanner — 1 Boring Candle")

SYMBOLS_50 = (
    "NSE:SBIN, NSE:LT, NSE:RELIANCE, NSE:TCS, NSE:INFY, NSE:HDFCBANK, NSE:SUNPHARMA, NSE:ICICIBANK,"
    " NSE:AXISBANK, NSE:KOTAKBANK, NSE:ETERNAL, NSE:BSE, NSE:SHRIRAMFIN, NSE:HINDALCO, NSE:HCLTECH,"
    " NSE:TATASTEEL, NSE:BHARTIARTL, NSE:BAJFINANCE, NSE:MARUTI, NSE:M&M, NSE:BAJAJ_AUTO, NSE:TRENT,"
    " NSE:APOLLOHOSP, NSE:TECHM, NSE:JSWSTEEL, NSE:MAXHEALTH, NSE:ADANIENT, NSE:EICHERMOT, NSE:BEL,"
    " NSE:INDIGO, NSE:ITC, NSE:NESTLEIND, NSE:TITAN, NSE:COALINDIA, NSE:CIPLA, NSE:ULTRACEMCO,"
    " NSE:JIOFIN, NSE:NTPC, NSE:TMPV, NSE:ADANIPORTS, NSE:HINDUNILVR, NSE:POWERGRID, NSE:HDFCLIFE,"
    " NSE:BAJAJFINSV, NSE:ONGC, NSE:GRASIM, NSE:ASIANPAINT, NSE:DRREDDY, NSE:SBILIFE, NSE:TATACONSUM"
)
SYMBOLS_NEXT_50 = (
    "NSE:DIVISLAB, NSE:TVSMOTOR, NSE:MOTHERSON, NSE:UNIONBANK, NSE:VAML, NSE:PNB, NSE:VEDL, NSE:CANBK,"
    " NSE:POWERINDIA, NSE:SIEMENS, NSE:TORNTPHARM, NSE:BANKBARODA, NSE:ADANIPOWER, NSE:SOLARINDS,"
    " NSE:ENRIN, NSE:IDEA, NSE:HAL, NSE:BOSCHLTD, NSE:HDFCAMC, NSE:MUTHOOTFIN, NSE:GAIL, NSE:WIPRO,"
    " NSE:ABB, NSE:HYUNDAI, NSE:CGPOWER, NSE:IOC, NSE:VBL, NSE:ADANIGREEN, NSE:GODREJCP, NSE:CHOLAFIN,"
    " NSE:POLYCAB, NSE:LTM, NSE:TMCV, NSE:DLF, NSE:TATAPOWER, NSE:HINDZINC, NSE:AMBUJACEM,"
    " NSE:ADANIENSOL, NSE:PFC, NSE:PIDILITIND, NSE:CUMMINSIND, NSE:BRITANNIA, NSE:ZYDUSLIFE, NSE:BPCL,"
    " NSE:MAZDOCK, NSE:DMART, NSE:JINDALSTEL, NSE:IRFC, NSE:BAJAJHLDNG, NSE:TATACAP"
)
PRESET_SYMBOLS = {
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS",
    "Nifty 50": SYMBOLS_50,
    "Nifty Next 50": SYMBOLS_NEXT_50,
    "Nifty 100": SYMBOLS_50 + ", " + SYMBOLS_NEXT_50,
}
INDEX_YF_MAP = {"NIFTY": "^NSEI", "NIFTY50": "^NSEI", "BANKNIFTY": "^NSEBANK", "CNXFINANCE": "NIFTY_FIN_SERVICE.NS"}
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


script_type = st.radio("Select Script Type", list(PRESET_SYMBOLS.keys()), horizontal=True)
if st.session_state.get("last_script_type") != script_type:
    st.session_state["last_script_type"] = script_type
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]
if "symbols_input_box" not in st.session_state:
    st.session_state["symbols_input_box"] = PRESET_SYMBOLS[script_type]

with st.expander("Select Time Intervals", expanded=True):
    selected_intervals = checkbox_group_with_select_all(list(TIMEFRAME_CONFIG.keys()), "tf", ["Daily", "Weekly"])
with st.expander("Select Zone Types & Patterns", expanded=False):
    selected_zone_types = checkbox_group_with_select_all(["Scan Demand", "Scan Supply"], "ztype", ["Scan Demand", "Scan Supply"])
    selected_patterns = checkbox_group_with_select_all(ALL_PATTERNS, "pat", ALL_PATTERNS)
with st.expander("Select Validation Types", expanded=False):
    selected_validations = checkbox_group_with_select_all(
        VALIDATION_OPTIONS, "val",
        ["Check Candle Behind Legin Covered", "Check White Area in Zone", "Check Legout formation", "Include legout covered check"],
    )

with st.form("scanner_form", clear_on_submit=False):
    symbols_text = st.text_input("Symbols (comma-separated):", key="symbols_input_box")
    ignore_distance_filter = st.checkbox("Include ALL old/far zones", value=True)
    max_distance_pct = st.number_input("Max distance %", min_value=0.1, max_value=500.0, value=100.0, step=5.0)
    q1, q2, q3 = st.columns(3)
    quick_white_area = q1.checkbox("White Area", value=True)
    quick_tr_atr = q2.checkbox("TR > ATR", value=False)
    quick_124 = q3.checkbox("1-2-4", value=False)
    scan_period_days = st.slider("Intraday max days", min_value=30, max_value=730, value=730, step=10)
    sort_order = st.selectbox("Sort zones by", ["Oldest first (Deepest history)", "Newest first", "Highest Score"])
    only_strong_zones = st.checkbox("Show ONLY Strong zones", value=False)
    include_chart = st.checkbox("Include stacked charts", value=True)
    show_all_charts = st.checkbox("Show ALL stacked charts", value=True)
    max_charts_show = st.number_input("Max charts (when Show ALL is OFF)", min_value=1, max_value=500, value=100, step=10)
    with st.expander("⚙️ Boring & Impulse Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        base_tol_ratio = c1.slider("Boring H-L / Leg-In (<=0.50)", 0.20, 0.50, 0.50, 0.05)
        leg_out_min_mult = c2.slider("Min Leg-Out / Leg-In", 1.00, 3.00, 1.25, 0.05)
        one_two_four_mult = c3.slider("1-2-4 Multiplier", 1.5, 6.0, 4.0, 0.5)
    scan_submitted = st.form_submit_button("🔍 Scan All History (MAX)", use_container_width=True)

active_validations = list(selected_validations)
for flag, name in [(quick_white_area, "Check White Area in Zone"), (quick_tr_atr, "Include TR > ATR"), (quick_124, "Include one two ka four check")]:
    if flag and name not in active_validations:
        active_validations.append(name)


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
    return df.sort_index()


@st.cache_data(ttl=300)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    try:
        if cfg.get("use_max"):
            raw = yf.download(yf_symbol, period="max", interval=cfg["yf_interval"], progress=False, auto_adjust=False, threads=False)
        else:
            raw = yf.download(yf_symbol, period=f"{min(days, cfg['max_days'])}d", interval=cfg["yf_interval"], progress=False, auto_adjust=False, threads=False)
        df = _clean_ohlc(raw)
        if df.empty and cfg["fallback_interval"]:
            df = _clean_ohlc(yf.download(yf_symbol, period=f"{min(days, 59)}d", interval=cfg["fallback_interval"], progress=False, auto_adjust=False, threads=False))
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा नाही"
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
    df["Range"] = (df["High"] - df["Low"]).clip(lower=1e-9)
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["BodyRatio"] = df["Body"] / df["Range"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["TR"], df["ATR"] = tr, tr.rolling(14, min_periods=1).mean()
    return df


def is_strictly_fresh(df: pd.DataFrame, out_end: int, is_demand: bool, proximal: float, distal: float) -> bool:
    if out_end + 1 >= len(df):
        return True
    future = df.iloc[out_end + 1 :]
    if future.empty:
        return True
    z_top, z_bot = max(float(proximal), float(distal)), min(float(proximal), float(distal))
    return bool((future["Low"] > z_top).all()) if is_demand else bool((future["High"] < z_bot).all())


def _has_white_area_alignment(leg_in_row: pd.Series, base_row: pd.Series, is_demand: bool) -> bool:
    b_hi, b_lo, l_hi, l_lo = float(base_row["High"]), float(base_row["Low"]), float(leg_in_row["High"]), float(leg_in_row["Low"])
    return (l_lo <= b_lo * 1.005 and b_hi <= l_hi * 1.005) if is_demand else (l_hi >= b_hi * 0.995 and b_lo >= l_lo * 0.995)


def scan_zones_for_df(
    df: pd.DataFrame, display_symbol: str, interval_label: str,
    base_tol: float, leg_out_min_mult: float, dist_limit_pct: float, ignore_dist: bool,
    allowed_types: list, allowed_patterns: list, validations: list, one_two_four_mult: float,
):
    results = []
    if len(df) < 12:
        return results
    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)
    only_1 = "Include 1 legout only" in val_set
    only_3 = "Include 3 legout only" in val_set
    spans = [1] if only_1 and not only_3 else ([3] if only_3 and not only_1 else [1, 3])
    half_limit = min(float(base_tol), 0.50)

    for span in spans:
        for i in range(2, len(df) - 1 - span):
            leg_in = df.iloc[i]
            leg_in_rng = float(leg_in["Range"])
            if leg_in_rng <= 0:
                continue
            avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or leg_in_rng)
            leg_in_br = float(leg_in["BodyRatio"])
            in_uw = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
            in_lw = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])
            if leg_in_rng < avg_rng * 1.20 or leg_in_br < 0.55:
                continue
            if "Check wick in legin" in val_set and max(in_uw, in_lw) > leg_in_rng * 0.25:
                continue

            leg_in_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
            prev_c = df.iloc[i - 1]
            if "Check Candle Behind Legin Covered" in val_set:
                if leg_in_bull and float(leg_in["Close"]) <= float(prev_c["High"]):
                    continue
                if (not leg_in_bull) and float(leg_in["Close"]) >= float(prev_c["Low"]):
                    continue

            b_pos = i + 1
            out_end = b_pos + span
            if out_end >= len(df):
                continue

            # फक्त १च बोरिंग कॅंडल: High-Low <= 0.50 * Leg-In Range (बॉडीवर कडक निर्बंध नाही)
            base_row = df.iloc[b_pos]
            max_boring_hl = leg_in_rng * half_limit
            base_hi, base_lo = float(base_row["High"]), float(base_row["Low"])
            base_hl = base_hi - base_lo
            if base_hl <= 0 or base_hl > max_boring_hl:
                continue

            out_slice = df.iloc[b_pos + 1 : out_end + 1]
            out_hi, out_lo = float(out_slice["High"].max()), float(out_slice["Low"].min())
            out_rng = out_hi - out_lo
            min_out_mult = max(float(leg_out_min_mult), 1.0)
            # Leg-Out >= Leg-In (समान किंवा मोठा)
            if out_rng < leg_in_rng or out_rng < leg_in_rng * min_out_mult:
                continue
            if float(out_slice["Range"].min()) < leg_in_rng:
                continue
            if float(out_slice["Body"].min()) < float(leg_in["Body"]) * 0.95:
                continue
            if float(out_slice["Range"].max()) < avg_rng * 1.25:
                continue

            out_br = float(out_slice["BodyRatio"].mean())
            min_out_br = 0.62 if "Check Legout formation" in val_set else 0.55
            if out_br < min_out_br:
                continue

            out_wick_total = float((out_slice["Range"] - out_slice["Body"]).sum())
            if out_wick_total > float(out_slice["Range"].sum()) * 0.35:
                continue

            if "Include TR > ATR" in val_set and not (float(out_slice["TR"].max()) > float(out_slice["ATR"].max())):
                continue

            out_open, out_close = float(out_slice["Open"].iloc[0]), float(out_slice["Close"].iloc[-1])
            if out_close > out_open and out_close >= base_hi and float(out_slice["Low"].min()) >= base_lo * 0.995:
                ztype, pattern = "Scan Demand", ("Demand (RBR)" if leg_in_bull else "Demand (DBR)")
                proximal, distal, is_demand, move_dist = base_hi, base_lo, True, out_close - base_hi
            elif out_close < out_open and out_close <= base_lo and float(out_slice["High"].max()) <= base_hi * 1.005:
                ztype, pattern = "Scan Supply", ("Supply (DBD)" if not leg_in_bull else "Supply (RBD)")
                proximal, distal, is_demand, move_dist = base_lo, base_hi, False, base_lo - out_close
            else:
                continue

            if "Check White Area in Zone" in val_set and not _has_white_area_alignment(leg_in, base_row, is_demand):
                continue
            if ztype not in allowed_types or pattern not in pat_set:
                continue
            if not is_strictly_fresh(df, out_end, is_demand, proximal, distal):
                continue

            if "Include legout covered check" in val_set:
                post_slice = df.iloc[out_end + 1 :]
                if not post_slice.empty:
                    if is_demand and float(post_slice["Close"].min()) <= proximal:
                        continue
                    if (not is_demand) and float(post_slice["Close"].max()) >= proximal:
                        continue

            risk = max(abs(proximal - distal), 1e-6)
            rr_ratio = move_dist / risk
            if rr_ratio < 1.5:
                continue
            if "Include one two ka four check" in val_set and rr_ratio < one_two_four_mult:
                continue

            dist_pct = abs(current_price - proximal) / current_price * 100.0
            if (not ignore_dist) and dist_pct > dist_limit_pct:
                continue

            leg_ratio = out_rng / leg_in_rng
            zone_ratio = risk / leg_in_rng
            score = round(min(leg_in_rng / max(avg_rng, 1e-9), 2.0) * 15 + min(leg_ratio, 3.0) * 18 + (1.0 - zone_ratio) * 25 + min(rr_ratio, 5.0) * 6, 1)
            quality = "Strong" if (leg_in_br >= 0.65 and out_br >= 0.62 and leg_ratio >= 1.5 and zone_ratio <= 0.50 and rr_ratio >= 2.0) else "Good"

            results.append({
                "Symbol": display_symbol, "TF": interval_label, "Type": "Demand" if is_demand else "Supply",
                "Pattern": pattern, "Quality": quality, "Score": score, "Status": "Fresh Zone",
                "Base": 1, "LegsOut": span, "Entry": round(proximal, 2), "Distal": round(distal, 2),
                "Dist %": round(dist_pct, 2), "leg_in_pos": i, "base_start_pos": b_pos, "base_end_pos": b_pos,
                "leg_out_pos": out_end, "formed_ts": df.index[out_end].timestamp(), "formed_time": str(df.index[out_end]),
            })

    seen, unique_results = set(), []
    for item in sorted(results, key=lambda x: x["Score"], reverse=True):
        k1 = (item["Symbol"], item["TF"], item["Type"], item["leg_in_pos"], item["base_start_pos"])
        k2 = (item["Symbol"], item["TF"], item["Pattern"], item["Entry"], item["Distal"], item["formed_time"])
        if k1 in seen or k2 in seen:
            continue
        seen.update([k1, k2])
        unique_results.append(item)
    return unique_results
def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    leg_in_pos, out_pos = int(zone["leg_in_pos"]), int(zone["leg_out_pos"])
    b_pos = int(zone["base_start_pos"])
    start_idx = max(0, leg_in_pos - 1)
    sub = df.iloc[start_idx : min(len(df) - 1, out_pos + 2) + 1]
    if len(sub) < 3:
        sub = df.tail(7)
    labels = [f"{i+1}:{ts.strftime('%d %b %H:%M')}" for i, ts in enumerate(sub.index)]
    b_idx = max(0, min(len(labels) - 1, b_pos - start_idx))
    entry, distal = float(zone["Entry"]), float(zone["Distal"])
    z_top, z_bot = max(entry, distal), min(entry, distal)
    is_dem = zone["Type"] == "Demand"

    fig = go.Figure(data=[go.Candlestick(
        x=labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
        increasing_line_color="#16a34a", increasing_fillcolor="#22c55e",
        decreasing_line_color="#dc2626", decreasing_fillcolor="#ef4444", whiskerwidth=0.4,
    )])
    fig.add_shape(
        type="rect", xref="x", yref="y",
        x0=b_idx - 0.45, x1=b_idx + 0.45,
        y0=z_bot, y1=z_top,
        fillcolor=("rgba(34,197,94,0.25)" if is_dem else "rgba(239,68,68,0.25)"),
        line=dict(color=("#15803d" if is_dem else "#b91c1c"), width=2.5),
    )
    y_min, y_max = min(float(sub["Low"].min()), z_bot), max(float(sub["High"].max()), z_top)
    pad = max((y_max - y_min) * 0.08, (z_top - z_bot) * 0.8, 1e-6)
    fig.update_xaxes(type="category", rangeslider_visible=False, showgrid=False, tickfont=dict(size=10))
    fig.update_yaxes(range=[y_min - pad, y_max + pad], side="right", showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_layout(
        title=dict(text=f"{zone['Symbol']} · {zone['TF']} · {zone['Pattern']} (1B)", font=dict(size=14, color="#111111"), x=0.02),
        showlegend=False, template="plotly_white", height=380, margin=dict(l=8, r=58, t=42, b=34),
    )
    return fig


if scan_submitted:
    raw_symbols = list(dict.fromkeys([s.strip() for s in symbols_text.split(",") if s.strip()]))
    if not raw_symbols or not selected_intervals or not selected_patterns:
        st.warning("कृपया किमान एक Symbol, Interval आणि Pattern निवडा.")
        st.stop()
    all_zones, df_cache, scan_errors = [], {}, []
    total = len(raw_symbols) * len(selected_intervals)
    prog, done = st.progress(0), 0
    for sym in raw_symbols:
        yf_sym = map_to_yf_symbol(sym)
        for tf in selected_intervals:
            df_ohlc, err = fetch_ohlc(yf_sym, tf, scan_period_days)
            if err:
                scan_errors.append(err)
            else:
                df_cache[(sym, tf)] = df_ohlc
                raw_found = scan_zones_for_df(
                    df_ohlc, sym, tf, float(base_tol_ratio), float(leg_out_min_mult),
                    float(max_distance_pct), bool(ignore_distance_filter),
                    selected_zone_types, selected_patterns, active_validations, float(one_two_four_mult),
                )
                strict_1b = []
                for z in raw_found:
                    bp, lp, op = int(z["base_start_pos"]), int(z["leg_in_pos"]), int(z["leg_out_pos"])
                    if bp - 1 != lp or op - bp != int(z.get("LegsOut", 1)):
                        continue
                    if lp - 1 >= 0:
                        prev_rng = float(df_ohlc["High"].iloc[lp - 1] - df_ohlc["Low"].iloc[lp - 1])
                        leg_rng = max(float(df_ohlc["High"].iloc[lp] - df_ohlc["Low"].iloc[lp]), 1e-9)
                        b_rng = float(df_ohlc["High"].iloc[bp] - df_ohlc["Low"].iloc[bp])
                        if prev_rng <= b_rng * 1.05:
                            continue
                        if b_rng > leg_rng * min(float(base_tol_ratio), 0.50):
                            continue
                    strict_1b.append(z)
                all_zones.extend(strict_1b)
            done += 1
            prog.progress(min(done / max(total, 1), 1.0))
    st.session_state["scan_rows"], st.session_state["scan_dfs"], st.session_state["scan_errors"] = all_zones, df_cache, scan_errors

for e in st.session_state.get("scan_errors", [])[:50]:
    st.warning(e)

rows = list(st.session_state.get("scan_rows", []))
dfs = st.session_state.get("scan_dfs", {})
if only_strong_zones:
    rows = [r for r in rows if r.get("Quality") == "Strong"]
if sort_order == "Oldest first (Deepest history)":
    rows = sorted(rows, key=lambda r: r.get("formed_ts", 0.0))
elif sort_order == "Newest first":
    rows = sorted(rows, key=lambda r: r.get("formed_ts", 0.0), reverse=True)
else:
    rows = sorted(rows, key=lambda r: (-r.get("Score", 0.0), r.get("formed_ts", 0.0)))

st.caption(f"Showing {len(rows)} STRICT 1-Boring Fresh Zone(s) — {sort_order}")

if rows:
    rows4 = [
        {
            "Symbol": r.get("Symbol", ""), "Time": r.get("TF", ""),
            "Pattern": str(r.get("Pattern", "")).replace("Demand ", "").replace("Supply ", "").strip("()"),
            "Entry": r.get("Entry", ""),
        }
        for r in rows
    ]
    st.dataframe(pd.DataFrame(rows4), use_container_width=True, hide_index=True)

    if include_chart:
        st.divider()
        st.subheader("📊 Stacked 1-Boring Fresh Zone Charts")
        shown = rows if show_all_charts else rows[: int(max_charts_show)]
        for idx, chosen in enumerate(shown, start=1):
            df_c = dfs.get((chosen["Symbol"], chosen["TF"]))
            if df_c is None or df_c.empty:
                continue
            st.markdown(f"**{idx}. {chosen['Symbol']}** | `{chosen['TF']}` | `{chosen['Pattern']}` | Entry `₹{chosen['Entry']}`")
            st.plotly_chart(build_zone_chart(df_c, chosen), use_container_width=True, key=f"chart_{idx}_{chosen['formed_ts']}", config={"displayModeBar": False})
