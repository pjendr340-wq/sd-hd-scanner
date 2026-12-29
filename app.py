from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Supply & Demand Zone Scanner", layout="wide")
st.title("Ravi R. Kumar S&D Scanner — Multi-TF Untested Zones")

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

TOP_15_CORE = (
    "NSE:RELIANCE, NSE:HDFCBANK, NSE:ICICIBANK, NSE:SBIN, NSE:BHARTIARTL, NSE:TCS, NSE:INFY, NSE:ITC,"
    " NSE:LT, NSE:AXISBANK, NSE:KOTAKBANK, NSE:M&M, NSE:SUNPHARMA, NSE:NTPC, NSE:POWERGRID"
)
TOP_25_CORE = (
    TOP_15_CORE
    + ", NSE:BAJFINANCE, NSE:HCLTECH, NSE:MARUTI, NSE:ULTRACEMCO, NSE:TITAN, NSE:COALINDIA, NSE:ONGC,"
    " NSE:BEL, NSE:JSWSTEEL, NSE:HINDALCO"
)

PRESET_SYMBOLS = {
    "50L Cr Group": MCAP_50L_CR,
    "1L Cr Group": MCAP_1L_CR,
    "Both Groups": MCAP_50L_CR + ", " + MCAP_1L_CR,
    "Top 15 Core": TOP_15_CORE,
    "Top 25 Core": TOP_25_CORE,
    "Indices": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:SENSEX",
    "Custom List": "",
}

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN",
}

TIMEFRAME_CONFIG = {
    "2h": {"yf_interval": "15m", "resample_rule": "120min", "offset": "15min", "max_days": 59, "deep_interval": "60m", "deep_rule": "120min", "deep_max_days": 730},
    "1h": {"yf_interval": "15m", "resample_rule": "60min", "offset": "15min", "max_days": 59, "deep_interval": "60m", "deep_rule": None, "deep_max_days": 730},
    "30m": {"yf_interval": "15m", "resample_rule": "30min", "offset": "15min", "max_days": 59},
    "15m": {"yf_interval": "15m", "resample_rule": None, "offset": None, "max_days": 59},
    "10m": {"yf_interval": "5m", "resample_rule": "10min", "offset": "15min", "max_days": 59},
    "5m": {"yf_interval": "5m", "resample_rule": None, "offset": None, "max_days": 59},
    "3m": {"yf_interval": "1m", "resample_rule": "3min", "offset": "15min", "max_days": 7},
    "2m": {"yf_interval": "1m", "resample_rule": "2min", "offset": "15min", "max_days": 7},
    "1m": {"yf_interval": "1m", "resample_rule": None, "offset": None, "max_days": 7},
}

ALL_TFS = list(TIMEFRAME_CONFIG.keys())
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
    if clean.endswith((".NS", ".BO")) or clean.startswith("^") or "-" in clean:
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
    idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
    df.index = idx
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.between_time("09:15", "15:29")


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlc(yf_symbol: str, tf: str, days: int):
    cfg = TIMEFRAME_CONFIG[tf]
    use_deep = int(days) > int(cfg["max_days"]) and "deep_interval" in cfg
    if use_deep:
        interval = cfg["deep_interval"]
        rule = cfg["deep_rule"]
        fetch_days = min(int(days), int(cfg["deep_max_days"]))
    else:
        interval = cfg["yf_interval"]
        rule = cfg["resample_rule"]
        fetch_days = min(int(days), int(cfg["max_days"]))
    try:
        raw = yf.download(
            yf_symbol,
            period=f"{fetch_days}d",
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        df = clean_ohlc_ist(raw)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({tf})"
        if rule:
            agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
            if "Volume" in df.columns:
                agg["Volume"] = "sum"
            df = (
                df.resample(rule, offset=cfg["offset"], label="left", closed="left")
                .agg(agg)
                .dropna(subset=["Open", "High", "Low", "Close"])
                .between_time("09:15", "15:29")
            )
        return df, None
    except Exception:
        return pd.DataFrame(), f"{yf_symbol} ({tf})"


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


def _has_excessive_wick(row: pd.Series, max_wick_ratio: float = 0.20) -> bool:
    rng = max(float(row["High"]) - float(row["Low"]), 1e-9)
    body_hi = max(float(row["Open"]), float(row["Close"]))
    body_lo = min(float(row["Open"]), float(row["Close"]))
    return ((float(row["High"]) - body_hi) / rng) > max_wick_ratio or ((body_lo - float(row["Low"])) / rng) > max_wick_ratio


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
    gap_ratio = 0.05 if relaxed else 0.15
    if is_demand:
        return ((o_lo - b_hi) >= base_rng * gap_ratio) or (l_lo <= b_lo and o_hi > b_hi)
    return ((b_lo - o_hi) >= base_rng * gap_ratio) or (l_hi >= b_hi and o_lo < b_lo)


def _legout_ok(leg_in: pd.Series, base_row: pd.Series, out_row: pd.Series, is_demand: bool, min_mult: float, relaxed: bool = False) -> bool:
    in_rng = float(leg_in["Range"])
    out_rng = float(out_row["Range"])
    if out_rng < in_rng * float(min_mult):
        return False
    min_body = 0.50 if relaxed else 0.65
    max_wick = 0.30 if relaxed else 0.20
    if float(out_row["BodyRatio"]) < min_body or _has_excessive_wick(out_row, max_wick_ratio=max_wick):
        return False
    if is_demand:
        return float(out_row["Close"]) > float(out_row["Open"]) and float(out_row["Close"]) > float(base_row["High"])
    return float(out_row["Close"]) < float(out_row["Open"]) and float(out_row["Close"]) < float(base_row["Low"])


def scan_zones(
    df,
    symbol,
    tf,
    validations,
    patterns,
    leg_mult,
    rr_min,
    dist_max,
    preset_mode,
    include_debug,
    disable_rr_check,
    disable_dist_check,
):
    if len(df) < 15:
        return [], {"dist": 0, "rr": 0}
    df = add_indicators(df)
    val_set, pat_set = set(validations), set(patterns)
    cmp_price = float(df["Close"].iloc[-1])
    relaxed = preset_mode.lower() == "relaxed"
    out = []
    cut_stats = {"dist": 0, "rr": 0}

    for i in range(4, len(df) - 2):
        leg_in, base_row, out_row = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
        in_rng, base_rng = float(leg_in["Range"]), float(base_row["Range"])
        if in_rng <= 0 or base_rng > in_rng * (0.55 if relaxed else 0.45):
            continue

        avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or in_rng)
        leg_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        out_bull = float(out_row["Close"]) > float(out_row["Open"])
        out_bear = float(out_row["Close"]) < float(out_row["Open"])

        if out_bull and float(out_row["Close"]) > float(base_row["High"]):
            ztype = "Demand"
            pattern = "Demand (RBR)" if leg_bull else "Demand (DBR)"
            proximal = float(base_row["High"])
            distal = min(float(base_row["Low"]), float(leg_in["Low"])) if pattern == "Demand (DBR)" else float(base_row["Low"])
            move_dist = float(out_row["Close"]) - proximal
        elif out_bear and float(out_row["Close"]) < float(base_row["Low"]):
            ztype = "Supply"
            pattern = "Supply (DBD)" if not leg_bull else "Supply (RBD)"
            proximal = float(base_row["Low"])
            distal = max(float(base_row["High"]), float(leg_in["High"])) if pattern == "Supply (RBD)" else float(base_row["High"])
            move_dist = proximal - float(out_row["Close"])
        else:
            continue

        if pattern not in pat_set:
            continue
        is_demand = ztype == "Demand"
        if not _is_strictly_untested(df, i + 2, is_demand, proximal, distal, base_row):
            continue

        failed = []
        min_in_body = 0.45 if relaxed else 0.58
        if float(leg_in["BodyRatio"]) < min_in_body or in_rng < avg_rng * (1.10 if relaxed else 1.25):
            failed.append("WeakLegIn")
        if "Check wick in legin" in val_set and _has_excessive_wick(leg_in, 0.30 if relaxed else 0.20):
            failed.append("WickInLegIn")
        if "Check Candle Behind Legin Covered" in val_set:
            prev_c = df.iloc[i - 1]
            if (leg_bull and float(leg_in["Close"]) <= float(prev_c["High"])) or ((not leg_bull) and float(leg_in["Close"]) >= float(prev_c["Low"])):
                failed.append("CandleBehindLegIn")
        if "Check Legout formation" in val_set and not _legout_ok(leg_in, base_row, out_row, is_demand, leg_mult, relaxed=relaxed):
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

        rr = move_dist / max(abs(proximal - distal), 1e-6)
        if "Include one two ka four check" in val_set and rr < rr_min:
            cut_stats["rr"] += 1
            if not disable_rr_check:
                failed.append(f"RR<{rr_min:g}")

        dist_pct = abs(cmp_price - proximal) / max(cmp_price, 1e-9) * 100.0
        if dist_pct > dist_max:
            cut_stats["dist"] += 1
            if not disable_dist_check:
                failed.append(f"Dist>{dist_max:g}%")

        if failed and not include_debug:
            continue

        formed_ts = df.index[i + 2]
        out.append(
            {
                "Symbol": symbol,
                "TF": tf,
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
                "formed_epoch": formed_ts.timestamp(),
                "formed_time": formed_ts.strftime("%Y-%m-%d %H:%M"),
            }
        )
    out.sort(key=lambda x: (x["Status"] != "PASS", x["Dist %"], x["formed_epoch"]))
    return out, cut_stats
def build_chart(df: pd.DataFrame, z: dict) -> go.Figure:
    in_pos, b_pos, out_pos = int(z["leg_in_pos"]), int(z["base_start_pos"]), int(z["leg_out_pos"])
    start, end = max(0, in_pos - 4), min(len(df), out_pos + 14)
    sub = df.iloc[start:end].copy()
    entry, distal = float(z["Entry"]), float(z["Distal"])
    z_top, z_bot = max(entry, distal), min(entry, distal)
    is_dem = z["Type"] == "Demand"

    x_vals = list(range(len(sub)))
    in_x = max(0, in_pos - start)
    b_x = max(0, b_pos - start)
    out_x = max(0, out_pos - start)

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=x_vals,
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                name="Price",
            )
        ]
    )

    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=max(0, b_x - 0.45),
        x1=len(sub) - 0.4,
        y0=z_bot,
        y1=z_top,
        fillcolor="rgba(22, 163, 74, 0.24)" if is_dem else "rgba(220, 38, 38, 0.24)",
        line=dict(color="#15803d" if is_dem else "#b91c1c", width=2),
    )

    # 1-to-3 structure markers: Leg-in -> Base -> Leg-out
    annotations = [
        dict(
            x=in_x,
            y=float(sub["Low"].iloc[in_x]) if is_dem else float(sub["High"].iloc[in_x]),
            text="Leg-In",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=28 if is_dem else -28,
            font=dict(size=11),
        ),
        dict(
            x=b_x,
            y=z_top if is_dem else z_bot,
            text="Base (1)",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-28 if is_dem else 28,
            font=dict(size=11),
        ),
        dict(
            x=out_x,
            y=float(sub["High"].iloc[out_x]) if is_dem else float(sub["Low"].iloc[out_x]),
            text="Leg-Out",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-28 if is_dem else 28,
            font=dict(size=11),
        ),
    ]

    cmp_val = float(z["CMP"])
    zone_thick_pct = abs(z_top - z_bot) / max(cmp_val, 1e-9) * 100.0
    flag_txt = " | Thin/Gap Zone" if (float(z["RR"]) > 25 or zone_thick_pct < 0.15) else ""

    fig.add_hline(y=cmp_val, line_dash="dot", annotation_text="CMP")
    fig.update_layout(
        title=f"{z['Symbol']} ({z['TF']}) — {z['Pattern']} | RR {z['RR']}{flag_txt}",
        annotations=annotations,
        xaxis_rangeslider_visible=False,
        height=470,
    )
    return fig


st.session_state.setdefault("sd_preset", "Strict")
st.session_state.setdefault("sd_validations", list(ALL_VALIDATIONS))
st.session_state.setdefault("sd_rr_min", 4.0)
st.session_state.setdefault("sd_leg_mult", 1.35)
st.session_state.setdefault("sd_dist_max", 6.0)
st.session_state.setdefault("sd_debug", False)
st.session_state.setdefault("sd_disable_rr", True)
st.session_state.setdefault("sd_disable_dist", True)

p1, p2, p3 = st.columns([1, 1, 2])
if p1.button("Strict Preset", use_container_width=True):
    st.session_state["sd_preset"] = "Strict"
    st.session_state["sd_validations"] = list(ALL_VALIDATIONS)
    st.session_state["sd_rr_min"], st.session_state["sd_leg_mult"], st.session_state["sd_dist_max"] = 4.0, 1.35, 6.0
    st.rerun()
if p2.button("Relaxed Preset", use_container_width=True):
    st.session_state["sd_preset"] = "Relaxed"
    st.session_state["sd_validations"] = [
        "Check Legout formation",
        "Check White Area in Zone",
        "Include TR > ATR",
        "Include legout covered check",
        "Include one two ka four check",
    ]
    st.session_state["sd_rr_min"], st.session_state["sd_leg_mult"], st.session_state["sd_dist_max"] = 2.5, 1.15, 12.0
    st.rerun()
include_debug = p3.toggle("Debug Mode (Failed Checks)", key="sd_debug")

r1, r2 = st.columns(2)
disable_rr_check = r1.toggle("Disable R:R Check (आरआरआर अट रद्द)", key="sd_disable_rr")
disable_dist_check = r2.toggle("Disable Distance Check (CMP जवळील अट रद्द)", key="sd_disable_dist")

g1, g2, g3 = st.columns([1, 2, 1])
group_name = g1.selectbox("Watchlist Group", list(PRESET_SYMBOLS.keys()), index=0)
selected_tfs = g2.multiselect("Timeframes (एकसोबत अनेक निवडा)", ALL_TFS, default=["15m", "1h"])
max_syms = g3.number_input("Max Symbols", min_value=1, max_value=100, value=60, step=5)

custom_text = ""
if group_name == "Custom List":
    custom_text = st.text_input("Custom Symbols (कॉमाने वेगळे करा)", value="NSE:RELIANCE, NSE:TCS, NSE:SBIN, NSE:SUNPHARMA")

validations = st.multiselect("Validations", ALL_VALIDATIONS, key="sd_validations")
patterns = st.multiselect("Patterns", ALL_PATTERNS, default=ALL_PATTERNS)

c1, c2, c3, c4 = st.columns(4)
days = c1.number_input("Lookback Days", min_value=3, max_value=730, value=730)
rr_min = c2.number_input("Min R:R (1-2-4)", min_value=1.0, max_value=10.0, step=0.5, key="sd_rr_min")
leg_mult = c3.number_input("Leg-out Min Mult", min_value=1.0, max_value=4.0, step=0.05, key="sd_leg_mult")
dist_max = c4.number_input("Max Dist %", min_value=0.5, max_value=35.0, step=0.5, key="sd_dist_max")

if st.button("Scan Untested Zones", use_container_width=True):
    if not selected_tfs:
        st.warning("किमान एक Timeframe निवडा.")
    else:
        raw_source = custom_text if group_name == "Custom List" else PRESET_SYMBOLS[group_name]
        raw_syms = [s.strip() for s in raw_source.split(",") if s.strip()][: int(max_syms)]
        tasks = [(sym, map_to_yf_symbol(sym), tf) for sym in raw_syms for tf in selected_tfs]
        dfs_map, all_zones, failed_count = {}, [], 0
        total_cuts = {"dist": 0, "rr": 0}

        progress = st.progress(0.0, text="Scanning...")
        done = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(fetch_ohlc, yf_sym, tf, int(days)): (sym, tf) for sym, yf_sym, tf in tasks}
            for fut in as_completed(futs):
                sym, tf = futs[fut]
                df_s, err = fut.result()
                done += 1
                progress.progress(done / max(len(tasks), 1), text=f"Scanned {done}/{len(tasks)}")
                if err or df_s.empty:
                    failed_count += 1
                    continue
                dfs_map[(sym, tf)] = df_s
                z_list, cuts = scan_zones(
                    df_s,
                    sym,
                    tf,
                    validations,
                    patterns,
                    leg_mult,
                    rr_min,
                    dist_max,
                    st.session_state["sd_preset"],
                    include_debug,
                    disable_rr_check,
                    disable_dist_check,
                )
                all_zones.extend(z_list)
                total_cuts["dist"] += cuts["dist"]
                total_cuts["rr"] += cuts["rr"]
        progress.empty()

        untested = [z for z in all_zones if z.get("Fresh") == "Untested" and (z.get("Status") == "PASS" or include_debug)]
        st.session_state["sd_dfs_map"] = dfs_map
        st.session_state["sd_zones"] = untested
        st.session_state["sd_cuts"] = total_cuts
        st.info(
            f"Symbols: {len(raw_syms)} | Fetched TF-pairs: {len(dfs_map)} | Failed/Empty: {failed_count} | "
            f"Untested Zones: {len(untested)} | Dist Flags (info): {total_cuts['dist']} | RR Flags (info): {total_cuts['rr']}"
        )

zones = list(st.session_state.get("sd_zones", []))
dfs_map = st.session_state.get("sd_dfs_map", {})
if zones:
    sort_by = st.selectbox("Sort Zones", ["Best RR", "Nearest CMP", "Oldest First"], index=0)
    if sort_by == "Nearest CMP":
        zones.sort(key=lambda x: (x["Status"] != "PASS", x["Dist %"], x["formed_epoch"]))
    elif sort_by == "Oldest First":
        zones.sort(key=lambda x: (x["Status"] != "PASS", x["formed_epoch"]))
    else:
        zones.sort(key=lambda x: (x["Status"] != "PASS", -x["RR"], x["Dist %"]))

    tbl = pd.DataFrame([{k: v for k, v in z.items() if not k.endswith("_pos") and k != "formed_epoch"} for z in zones])
    st.dataframe(tbl, use_container_width=True)
    sel = st.selectbox(
        "Chart साठी झोन निवडा",
        range(len(zones)),
        format_func=lambda i: f"{zones[i]['Symbol']} | {zones[i]['TF']} | {zones[i]['Pattern']} | {zones[i]['Status']} | {zones[i]['formed_time']}",
    )
    z = zones[sel]
    key = (z["Symbol"], z["TF"])
    if key in dfs_map:
        st.plotly_chart(build_chart(dfs_map[key], z), use_container_width=True)
        
