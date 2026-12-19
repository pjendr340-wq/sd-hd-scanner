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
    bucket_view = st.selectbox(
        "Zone Distance View",
        ["All (Near + Near-Far + Far + Distant)", "Near (<=3%)", "Near-Far (3-10%)", "Far (10-25%)", "Distant (>25%)"],
    )
    age_view = st.selectbox(
        "Zone Timing View (Age)",
        ["All Timing", "Recent (<=7d)", "Mid-Age (7-30d)", "Old (30-180d)", "Deep History (>180d)"],
    )
    q1, q2, q3 = st.columns(3)
    quick_white_area = q1.checkbox("White Area", value=True)
    quick_tr_atr = q2.checkbox("TR > ATR", value=False)
    quick_124 = q3.checkbox("1-2-4", value=False)
    scan_period_days = st.slider("Intraday max days", min_value=30, max_value=730, value=730, step=10)
    sort_order = st.selectbox("Sort zones by", ["Near to Distant (Dist %)", "Newest first", "Oldest first (Deepest history)", "Highest Score"])
    only_strong_zones = st.checkbox("Show ONLY Strong zones", value=False)
    include_chart = st.checkbox("Include stacked charts", value=True)
    show_all_charts = st.checkbox("Show ALL stacked charts", value=True)
    max_charts_show = st.number_input("Max charts (when Show ALL is OFF)", min_value=1, max_value=500, value=100, step=10)
    with st.expander("⚙️ Boring & Impulse Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        base_tol_ratio = c1.slider("Boring H-L / Leg-In (<=0.50)", 0.20, 0.50, 0.50, 0.05)
        leg_out_min_mult = c2.slider("Min Leg-Out / Leg-In", 1.00, 3.00, 1.00, 0.05)
        one_two_four_mult = c3.slider("1-2-4 Multiplier", 1.5, 6.0, 4.0, 0.5)
    scan_submitted = st.form_submit_button("🔍 Scan All History (MAX)", use_container_width=True)

active_validations = list(selected_validations)
for flag, name in [
    (quick_white_area, "Check White Area in Zone"),
    (quick_tr_atr, "Include TR > ATR"),
    (quick_124, "Include one two ka four check"),
]:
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
    if is_demand:
        return bool((future["Low"] > z_top).all() and (future["Close"] > z_top).all())
    return bool((future["High"] < z_bot).all() and (future["Close"] < z_bot).all())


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
    latest_ts = float(df.index[-1].timestamp())

    val_set, pat_set = set(validations), set(allowed_patterns)
    half_limit = min(float(base_tol), 0.50)

    for i in range(2, len(df) - 2):
        leg_in = df.iloc[i]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue
        avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or leg_in_rng)
        leg_in_br = float(leg_in["BodyRatio"])
        in_uw = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
        in_lw = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])

        if leg_in_rng < avg_rng * 1.30 or leg_in_br < 0.60:
            continue
        if "Check wick in legin" in val_set and max(in_uw, in_lw) > leg_in_rng * 0.30:
            continue

        leg_in_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        prev_c = df.iloc[i - 1]
        if "Check Candle Behind Legin Covered" in val_set:
            if leg_in_bull and float(leg_in["Close"]) <= float(prev_c["High"]):
                continue
            if (not leg_in_bull) and float(leg_in["Close"]) >= float(prev_c["Low"]):
                continue

        b_pos = i + 1
        out_end = i + 2
        if out_end >= len(df):
            continue

        base_row = df.iloc[b_pos]
        max_boring_hl = leg_in_rng * half_limit
        base_hi, base_lo = float(base_row["High"]), float(base_row["Low"])
        base_hl = base_hi - base_lo
        if base_hl <= 0 or base_hl > max_boring_hl:
            continue

        out_row = df.iloc[out_end]
        out_rng = float(out_row["Range"])
        min_out_mult = max(float(leg_out_min_mult), 1.0)
        if out_rng < leg_in_rng * min_out_mult:
            continue

        out_br = float(out_row["BodyRatio"])
        min_out_br = 0.58 if "Check Legout formation" in val_set else 0.52
        if out_br < min_out_br:
            continue

        if "Include TR > ATR" in val_set and not (float(out_row["TR"]) > float(out_row["ATR"])):
            continue

        out_open, out_close = float(out_row["Open"]), float(out_row["Close"])
        if out_close > out_open and out_close >= base_hi and float(out_row["Low"]) >= base_lo * 0.995:
            ztype, pattern = "Scan Demand", ("Demand (RBR)" if leg_in_bull else "Demand (DBR)")
            proximal, distal, is_demand, move_dist = base_hi, base_lo, True, out_close - base_hi
        elif out_close < out_open and out_close <= base_lo and float(out_row["High"]) <= base_hi * 1.005:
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
        if rr_ratio < 1.25:
            continue
        if "Include one two ka four check" in val_set and rr_ratio < one_two_four_mult:
            continue

        dist_pct = abs(current_price - proximal) / current_price * 100.0
        if (not ignore_dist) and dist_pct > dist_limit_pct:
            continue

        leg_ratio = out_rng / leg_in_rng
        zone_ratio = risk / leg_in_rng
        score = round(min(leg_in_rng / max(avg_rng, 1e-9), 2.0) * 15 + min(leg_ratio, 3.0) * 18 + (1.0 - zone_ratio) * 25 + min(rr_ratio, 5.0) * 6, 1)
        quality = "Strong" if (leg_in_br >= 0.65 and out_br >= 0.60 and leg_ratio >= 1.25 and zone_ratio <= 0.50 and rr_ratio >= 2.0) else "Good"

        formed_ts = float(df.index[out_end].timestamp())
        age_bucket, age_days = classify_age_bucket(formed_ts, latest_ts)

        results.append({
            "Symbol": display_symbol, "TF": interval_label, "Type": "Demand" if is_demand else "Supply",
            "Pattern": pattern, "Quality": quality, "Score": score, "Status": "Fresh Zone",
            "Bucket": classify_distance_bucket(dist_pct),
            "Timing": age_bucket, "Age (d)": age_days,
            "Base": 1, "LegsOut": 1, "Entry": round(proximal, 2), "Distal": round(distal, 2),
            "Dist %": round(dist_pct, 2), "leg_in_pos": i, "base_start_pos": b_pos, "base_end_pos": b_pos,
            "leg_out_pos": out_end, "formed_ts": formed_ts, "formed_time": str(df.index[out_end]),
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
        title=dict(text=f"{zone['Symbol']} · {zone['TF']} · {zone['Pattern']} · {zone['Bucket']} · {zone['Timing']}", font=dict(size=14, color="#111111"), x=0.02),
        showlegend=False, template="plotly_white", height=380, margin=dict(l=8, r=58, t=42, b=34),
    )
    return fig


if scan_submitted:
    raw_symbols = list(dict.fromkeys([s.strip() for s in symbols_text.split(",") if s.strip()]))
    if not raw_symbols or not selected_intervals or not selected_patterns or not selected_zone_types:
        st.warning("कृपया किमान एक Symbol, Interval, Zone Type आणि Pattern निवडा.")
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
                df_prep = prepare_indicators(df_ohlc)
                df_cache[(sym, tf)] = df_prep
                zones = scan_zones_for_df(
                    df=df_prep,
                    display_symbol=sym,
                    interval_label=tf,
                    base_tol=base_tol_ratio,
                    leg_out_min_mult=leg_out_min_mult,
                    dist_limit_pct=max_distance_pct,
                    ignore_dist=ignore_distance_filter,
                    allowed_types=selected_zone_types,
                    allowed_patterns=selected_patterns,
                    validations=active_validations,
                    one_two_four_mult=one_two_four_mult,
                )
                all_zones.extend(zones)
            done += 1
            prog.progress(min(done / max(total, 1), 1.0))

    if only_strong_zones:
        all_zones = [z for z in all_zones if z["Quality"] == "Strong"]

    if sort_order == "Near to Distant (Dist %)":
        all_zones.sort(key=lambda x: x["Dist %"])
    elif sort_order == "Newest first":
        all_zones.sort(key=lambda x: x["formed_ts"], reverse=True)
    elif sort_order == "Oldest first (Deepest history)":
        all_zones.sort(key=lambda x: x["formed_ts"])
    else:
        all_zones.sort(key=lambda x: x["Score"], reverse=True)

    buckets_order = ["Near (<=3%)", "Near-Far (3-10%)", "Far (10-25%)", "Distant (>25%)"]
    counts = {b: sum(1 for z in all_zones if z["Bucket"] == b) for b in buckets_order}

    st.subheader(
        f"एकूण Fresh 1B Zones: {len(all_zones)} | "
        f"Near: {counts['Near (<=3%)']} | Near-Far: {counts['Near-Far (3-10%)']} | "
        f"Far: {counts['Far (10-25%)']} | Distant: {counts['Distant (>25%)']}"
    )

    filtered_zones = all_zones
    if not bucket_view.startswith("All"):
        filtered_zones = [z for z in filtered_zones if z["Bucket"] == bucket_view]
    if age_view != "All Timing":
        filtered_zones = [z for z in filtered_zones if z["Timing"] == age_view]

    display_cols = ["Bucket", "Timing", "Age (d)", "Symbol", "TF", "Type", "Pattern", "Quality", "Score", "Entry", "Distal", "Dist %", "formed_time"]

    if filtered_zones:
        if bucket_view.startswith("All") and age_view == "All Timing":
            for b in buckets_order:
                b_zones = [z for z in all_zones if z["Bucket"] == b]
                st.markdown(f"### {b} ({len(b_zones)})")
                if b_zones:
                    st.dataframe(pd.DataFrame(b_zones)[display_cols], use_container_width=True, hide_index=True)
                else:
                    st.caption("या विभागात झोन नाहीत.")
        else:
            st.dataframe(pd.DataFrame(filtered_zones)[display_cols], use_container_width=True, hide_index=True)

        if include_chart:
            charts_to_show = filtered_zones if show_all_charts else filtered_zones[: int(max_charts_show)]
            for idx, z in enumerate(charts_to_show):
                key = (z["Symbol"], z["TF"])
                if key in df_cache:
                    st.plotly_chart(build_zone_chart(df_cache[key], z), use_container_width=True, key=f"chart_{idx}_{z['Symbol']}_{z['TF']}_{z['formed_ts']}")
    else:
        st.info("निवडलेल्या विभागात कोणताही Fresh 1B Zone सापडला नाही.")

    if scan_errors:
        with st.expander(f"डेटा त्रुटी / Warnings ({len(scan_errors)})", expanded=False):
            for e in scan_errors:
                st.write(e)
