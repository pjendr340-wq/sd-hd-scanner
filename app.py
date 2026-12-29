from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Supply & Demand Zone Scanner", layout="wide")

st.markdown(
    """
<style>
    .stApp { background-color: #ffffff; color: #111111; }
    label, .stMarkdown, .stText, p, h1, h2, h3, span, div { color: #111111; }
    div[data-testid="stExpander"] { background-color: #f8f9fa; border: 1px solid #d0d7de; border-radius: 8px; }
    div.stButton > button, button[kind="formSubmit"] {
        background-color: #1f6feb; color: #ffffff !important; border: 1px solid #1f6feb;
        border-radius: 8px; padding: 0.6rem 1.2rem; font-weight: 700;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.title("Ravi R. Kumar S&D Scanner — Pure Fresh Untested Zones")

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
    "NSE:LUPIN, NSE:COFORGE, NSE:NYKAA, NSE:JPL, NSE:AUROPHARMA, NSE:WELCORP, NSE:JSL, NSE:KALYANKJIL,"
    " NSE:POLICYBZR, NSE:ASTERDM, NSE:FORTIS, NSE:COROMANDEL, NSE:RBLBANK, NSE:GLAND, NSE:OBEROIRLTY,"
    " NSE:ASHOKLEY, NSE:TATACOMM, NSE:GODREJPROP, NSE:BHARATFORG, NSE:NAUKRI, NSE:SONACOMS, NSE:PRESTIGE,"
    " NSE:UNOMINDA, NSE:RADICO, NSE:PHOENIXLTD"
)

PRESET_SYMBOLS = {
    "50L Cr Group": MCAP_50L_CR,
    "1L Cr Group": MCAP_1L_CR,
    "Both Groups": MCAP_50L_CR + ", " + MCAP_1L_CR,
    "Indices": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:SENSEX",
}
INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN",
}
TIMEFRAME_CONFIG = {
    "2h": {"yf_interval": "15m", "resample_rule": "120min", "offset": "15min", "max_days": 59, "fallback_interval": "60m"},
    "1h": {"yf_interval": "15m", "resample_rule": "60min", "offset": "15min", "max_days": 59, "fallback_interval": "60m"},
    "30m": {"yf_interval": "15m", "resample_rule": "30min", "offset": "15min", "max_days": 59, "fallback_interval": None},
    "15m": {"yf_interval": "15m", "resample_rule": None, "offset": None, "max_days": 59, "fallback_interval": None},
    "10m": {"yf_interval": "5m", "resample_rule": "10min", "offset": "15min", "max_days": 59, "fallback_interval": None},
    "5m": {"yf_interval": "5m", "resample_rule": None, "offset": None, "max_days": 59, "fallback_interval": None},
    "3m": {"yf_interval": "1m", "resample_rule": "3min", "offset": "15min", "max_days": 7, "fallback_interval": None},
}
ALL_PATTERNS = ["Demand (DBR)", "Demand (RBR)", "Supply (RBD)", "Supply (DBD)"]
ALL_VALIDATIONS = [
    "Check Candle Behind Legin Covered",
    "Check White Area in Zone",
    "Check Legout formation",
    "Check wick in legin",
    "Include TR > ATR",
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


def clean_ohlc_ist(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(cols):
        return pd.DataFrame()
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    df.index = idx
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.between_time("09:15", "15:29")


@st.cache_data(ttl=180)
def fetch_ohlc(yf_symbol: str, interval_label: str, days: int):
    cfg = TIMEFRAME_CONFIG[interval_label]
    fetch_days = min(int(days), int(cfg["max_days"]))
    try:
        raw = yf.download(
            yf_symbol,
            period=f"{fetch_days}d",
            interval=cfg["yf_interval"],
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        df = clean_ohlc_ist(raw)
        if df.empty and cfg["fallback_interval"]:
            raw_fb = yf.download(
                yf_symbol,
                period=f"{fetch_days}d",
                interval=cfg["fallback_interval"],
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            df = clean_ohlc_ist(raw_fb)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol}: डेटा मिळाला नाही"
        if cfg["resample_rule"]:
            agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
            if "Volume" in df.columns:
                agg["Volume"] = "sum"
            df = (
                df.resample(cfg["resample_rule"], offset=cfg["offset"], label="left", closed="left")
                .agg(agg)
                .dropna(subset=["Open", "High", "Low", "Close"])
                .between_time("09:15", "15:29")
            )
        return (df, None) if not df.empty else (pd.DataFrame(), f"{yf_symbol}: कँडल्स रिकाम्या आहेत")
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol}: {exc}"


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Range"] = (out["High"] - out["Low"]).clip(lower=1e-9)
    out["Body"] = (out["Close"] - out["Open"]).abs()
    out["BodyRatio"] = out["Body"] / out["Range"]
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [out["High"] - out["Low"], (out["High"] - prev_close).abs(), (out["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["TR"] = tr
    out["ATR"] = tr.rolling(14, min_periods=1).mean()
    return out


def _has_excessive_wick(row: pd.Series, max_wick_ratio: float = 0.25) -> bool:
    rng = max(float(row["High"]) - float(row["Low"]), 1e-9)
    body_hi = max(float(row["Open"]), float(row["Close"]))
    body_lo = min(float(row["Open"]), float(row["Close"]))
    upper_wick = float(row["High"]) - body_hi
    lower_wick = body_lo - float(row["Low"])
    return (upper_wick / rng) > max_wick_ratio or (lower_wick / rng) > max_wick_ratio


def _is_strictly_untested(df: pd.DataFrame, out_end: int, is_demand: bool, proximal: float, distal: float, base_row: pd.Series, eps: float = 1e-6) -> bool:
    if out_end + 1 >= len(df):
        return True
    fut = df.iloc[out_end + 1 :]
    if fut.empty:
        return True
    z_top = max(float(proximal), float(distal), float(base_row["High"]))
    z_bot = min(float(proximal), float(distal), float(base_row["Low"]))
    if is_demand:
        return not bool(((fut["Low"] <= z_top + eps) | (fut["Close"] <= z_top + eps)).any())
    return not bool(((fut["High"] >= z_bot - eps) | (fut["Close"] >= z_bot - eps)).any())


def _white_area_ok(leg_in: pd.Series, base_row: pd.Series, out_row: pd.Series, is_demand: bool, relaxed: bool = False) -> bool:
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    o_hi, o_lo = float(out_row["High"]), float(out_row["Low"])
    l_hi, l_lo = float(leg_in["High"]), float(leg_in["Low"])
    base_rng = max(b_hi - b_lo, 1e-9)
    gap_ratio = 0.03 if relaxed else 0.10
    wick_tol = 0.015 if relaxed else 0.003
    if is_demand:
        return ((o_lo - b_hi) >= base_rng * gap_ratio) or ((l_lo <= b_lo * (1.0 + wick_tol)) and (o_hi > b_hi))
    return ((b_lo - o_hi) >= base_rng * gap_ratio) or ((l_hi >= b_hi * (1.0 - wick_tol)) and (o_lo < b_lo))


def _legout_ok(leg_in: pd.Series, base_row: pd.Series, out_row: pd.Series, is_demand: bool, min_mult: float, relaxed: bool = False) -> bool:
    in_rng = float(leg_in["Range"])
    out_rng = float(out_row["Range"])
    if out_rng < in_rng * float(min_mult):
        return False
    min_body_ratio = 0.45 if relaxed else 0.60
    max_wick_ratio = 0.40 if relaxed else 0.25
    if float(out_row["BodyRatio"]) < min_body_ratio or _has_excessive_wick(out_row, max_wick_ratio=max_wick_ratio):
        return False
    if is_demand:
        return float(out_row["Close"]) > float(out_row["Open"]) and float(out_row["Close"]) >= float(base_row["High"])
    return float(out_row["Close"]) < float(out_row["Open"]) and float(out_row["Close"]) <= float(base_row["Low"])


def scan_ravi_sd_zones(
    df: pd.DataFrame,
    symbol: str,
    tf: str,
    validations: list[str],
    allowed_patterns: list[str],
    base_tol: float = 0.50,
    leg_out_min_mult: float = 1.25,
    one_two_four_mult: float = 4.0,
    dist_limit_pct: float = 10.0,
    preset_mode: str = "Strict",
    include_debug: bool = False,
) -> list[dict]:
    if len(df) < 15:
        return []
    df = add_indicators(df)
    val_set = set(validations)
    pat_set = set(allowed_patterns)
    cmp_price = float(df["Close"].iloc[-1])
    relaxed = preset_mode.lower() == "relaxed"
    zones = []

    for i in range(4, len(df) - 2):
        leg_in = df.iloc[i]
        base_row = df.iloc[i + 1]
        out_row = df.iloc[i + 2]
        in_rng = float(leg_in["Range"])
        base_rng = float(base_row["Range"])
        if in_rng <= 0 or base_rng > in_rng * min(base_tol, 0.65 if relaxed else 0.50):
            continue

        avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or in_rng)
        leg_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        out_bull = float(out_row["Close"]) > float(out_row["Open"])
        out_bear = float(out_row["Close"]) < float(out_row["Open"])

        if out_bull and float(out_row["Close"]) >= float(base_row["High"]):
            ztype = "Demand"
            pattern = "Demand (RBR)" if leg_bull else "Demand (DBR)"
            proximal = float(base_row["High"])
            distal = float(base_row["Low"])
            move_dist = float(out_row["Close"]) - proximal
        elif out_bear and float(out_row["Close"]) <= float(base_row["Low"]):
            ztype = "Supply"
            pattern = "Supply (DBD)" if not leg_bull else "Supply (RBD)"
            proximal = float(base_row["Low"])
            distal = float(base_row["High"])
            move_dist = proximal - float(out_row["Close"])
        else:
            continue

        if pattern not in pat_set:
            continue
        is_demand = ztype == "Demand"

        if not _is_strictly_untested(df, i + 2, is_demand, proximal, distal, base_row):
            continue

        failed = []
        if in_rng < avg_rng * (1.02 if relaxed else 1.15):
            failed.append("LegInRange")
        if "Check wick in legin" in val_set and _has_excessive_wick(leg_in, 0.40 if relaxed else 0.25):
            failed.append("WickInLegIn")
        if "Check Candle Behind Legin Covered" in val_set:
            prev_c = df.iloc[i - 1]
            if (leg_bull and float(leg_in["Close"]) <= float(prev_c["High"])) or ((not leg_bull) and float(leg_in["Close"]) >= float(prev_c["Low"])):
                failed.append("CandleBehindLegIn")
        if "Check Legout formation" in val_set and not _legout_ok(leg_in, base_row, out_row, is_demand, leg_out_min_mult, relaxed=relaxed):
            failed.append("LegOutFormation")
        if "Check White Area in Zone" in val_set and not _white_area_ok(leg_in, base_row, out_row, is_demand, relaxed=relaxed):
            failed.append("WhiteArea")
        if "Include TR > ATR" in val_set and not (float(out_row["TR"]) > float(out_row["ATR"])):
            failed.append("TR>ATR")
        if "Include legout covered check" in val_set:
            fut = df.iloc[i + 3 :]
            if not fut.empty:
                z_top, z_bot = max(proximal, distal), min(proximal, distal)
                if (is_demand and float(fut["Low"].min()) <= z_top) or ((not is_demand) and float(fut["High"].max()) >= z_bot):
                    failed.append("LegOutCovered")

        risk = max(abs(proximal - distal), 1e-6)
        rr = move_dist / risk
        if "Include one two ka four check" in val_set and rr < one_two_four_mult:
            failed.append(f"RR<{one_two_four_mult:g}")

        dist_pct = abs(cmp_price - proximal) / max(cmp_price, 1e-9) * 100.0
        if dist_pct > dist_limit_pct:
            failed.append(f"Dist>{dist_limit_pct:g}%")

        if failed and not include_debug:
            continue

        zones.append(
            {
                "Symbol": symbol,
                "TF": tf,
                "Preset": preset_mode,
                "Fresh": "Untested",
                "Type": ztype,
                "Pattern": pattern,
                "Status": "PASS" if not failed else "FAIL (Debug)",
                "Failed Checks": ", ".join(failed) if failed else "None",
                "RR": round(rr, 2),
                "Entry": round(proximal, 2),
                "Distal": round(distal, 2),
                "CMP": round(cmp_price, 2),
                "Dist %": round(dist_pct, 2),
                "leg_in_pos": i,
                "base_start_pos": i + 1,
                "leg_out_pos": i + 2,
                "formed_time": df.index[i + 2].strftime("%Y-%m-%d %H:%M"),
            }
        )
    return sorted(zones, key=lambda x: (x["Status"] != "PASS", -x["RR"]))


def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    in_pos, b_pos, out_pos = int(zone["leg_in_pos"]), int(zone["base_start_pos"]), int(zone["leg_out_pos"])
    start, end = max(0, in_pos - 5), min(len(df), out_pos + 15)
    sub = df.iloc[start:end].copy()
    entry, distal = float(zone["Entry"]), float(zone["Distal"])
    z_top, z_bot = max(entry, distal), min(entry, distal)
    is_dem = zone["Type"] == "Demand"

    fig = go.Figure(
        data=[go.Candlestick(x=list(range(len(sub))), open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"])]
    )
    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=max(0, b_pos - start - 0.45),
        x1=len(sub) - 0.4,
        y0=z_bot,
        y1=z_top,
        fillcolor="rgba(22, 163, 74, 0.22)" if is_dem else "rgba(220, 38, 38, 0.22)",
        line=dict(color="#15803d" if is_dem else "#b91c1c", width=2),
    )
    fig.add_hline(y=float(zone["CMP"]), line_dash="dot", annotation_text="CMP")
    fig.update_layout(
        title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} | Untested | RR {zone['RR']}",
        xaxis_rangeslider_visible=False,
        height=460,
    )
    return fig


def _init_state():
    defaults = {
        "sd_preset": "Strict",
        "sd_validations": list(ALL_VALIDATIONS),
        "sd_rr_min": 4.0,
        "sd_leg_mult": 1.25,
        "sd_dist_max": 10.0,
        "sd_debug": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(mode: str):
    st.session_state["sd_preset"] = mode
    if mode == "Strict":
        st.session_state["sd_validations"] = list(ALL_VALIDATIONS)
        st.session_state["sd_rr_min"] = 4.0
        st.session_state["sd_leg_mult"] = 1.25
        st.session_state["sd_dist_max"] = 10.0
    else:
        st.session_state["sd_validations"] = [
            "Check Legout formation",
            "Check White Area in Zone",
            "Include TR > ATR",
            "Include legout covered check",
        ]
        st.session_state["sd_rr_min"] = 2.0
        st.session_state["sd_leg_mult"] = 1.05
        st.session_state["sd_dist_max"] = 20.0


_init_state()
st.caption("Mode: Only Untested (Fresh) Zones — Tested zones are strictly excluded.")

p1, p2, p3 = st.columns([1, 1, 2])
if p1.button("Strict Preset", use_container_width=True):
    _apply_preset("Strict")
    st.rerun()
if p2.button("Relaxed Preset", use_container_width=True):
    _apply_preset("Relaxed")
    st.rerun()
include_debug = p3.toggle("Debug Mode (Failed Checks)", key="sd_debug")

g1, g2, g3 = st.columns(3)
group_name = g1.selectbox("Watchlist Group", list(PRESET_SYMBOLS.keys()), index=0)
tf = g2.selectbox("Timeframe", list(TIMEFRAME_CONFIG.keys()), index=3)
days = g3.number_input("Lookback Days", min_value=3, max_value=59, value=25)

validations = st.multiselect("Validations (Ravi Sir Rules)", ALL_VALIDATIONS, key="sd_validations")
patterns = st.multiselect("Patterns", ALL_PATTERNS, default=ALL_PATTERNS)

c1, c2, c3 = st.columns(3)
rr_min = c1.number_input("Min R:R (1-2-4)", min_value=1.0, max_value=10.0, step=0.5, key="sd_rr_min")
leg_mult = c2.number_input("Leg-out Min Mult", min_value=1.0, max_value=4.0, step=0.05, key="sd_leg_mult")
dist_max = c3.number_input("Max Dist %", min_value=1.0, max_value=50.0, step=1.0, key="sd_dist_max")

if st.button("Scan Untested Zones", use_container_width=True):
    raw_syms = [s.strip() for s in PRESET_SYMBOLS[group_name].split(",") if s.strip()]
    yf_map = {s: map_to_yf_symbol(s) for s in raw_syms}
    dfs = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_ohlc, yf_sym, tf, int(days)): sym for sym, yf_sym in yf_map.items()}
        for fut in as_completed(futs):
            sym = futs[fut]
            df_s, err = fut.result()
            if err is None and not df_s.empty:
                dfs[sym] = df_s

    all_zones = []
    for sym, df_s in dfs.items():
        all_zones.extend(
            scan_ravi_sd_zones(
                df=df_s,
                symbol=sym,
                tf=tf,
                validations=validations,
                allowed_patterns=patterns,
                leg_out_min_mult=leg_mult,
                one_two_four_mult=rr_min,
                dist_limit_pct=dist_max,
                preset_mode=st.session_state["sd_preset"],
                include_debug=include_debug,
            )
        )

    untested = [z for z in all_zones if z.get("Fresh") == "Untested" and (z.get("Status") == "PASS" or include_debug)]
    if not untested:
        st.warning("कोणताही Untested झोन मिळालेला नाही.")
    else:
        st.session_state["sd_last_dfs"] = dfs
        st.session_state["sd_last_zones"] = untested

if "sd_last_zones" in st.session_state and st.session_state["sd_last_zones"]:
    untested = st.session_state["sd_last_zones"]
    dfs = st.session_state["sd_last_dfs"]
    tbl = pd.DataFrame([{k: v for k, v in z.items() if not k.endswith("_pos")} for z in untested])
    st.dataframe(tbl, use_container_width=True)
    idx_sel = st.selectbox(
        "Chart साठी Untested झोन निवडा",
        range(len(untested)),
        format_func=lambda i: f"{untested[i]['Symbol']} | {untested[i]['Pattern']} | {untested[i]['Status']} | {untested[i]['formed_time']}",
    )
    z = untested[idx_sel]
    if z["Symbol"] in dfs:
        st.plotly_chart(build_zone_chart(dfs[z["Symbol"]], z), use_container_width=True)
