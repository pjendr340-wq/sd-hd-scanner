from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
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
        border-radius: 8px; padding: 0.6rem 1.4rem; font-weight: 700;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.title("Ravi R. Kumar S&D Scanner — Pure Fresh 1B Built Zones")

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
VALIDATION_OPTIONS = [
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


def checkbox_group_with_select_all(label_list, key_prefix, default_selected=None):
    default_selected = default_selected or []
    all_key = f"{key_prefix}_all"
    if all_key not in st.session_state:
        st.session_state[all_key] = set(label_list) == set(default_selected)

    def _toggle():
        v = st.session_state[all_key]
        for k in label_list:
            st.session_state[f"{key_prefix}_{k}"] = v

    st.checkbox("Select All", key=all_key, on_change=_toggle)
    cols = st.columns(min(len(label_list), 7))
    out = []
    for idx, item in enumerate(label_list):
        k = f"{key_prefix}_{item}"
        if k not in st.session_state:
            st.session_state[k] = item in default_selected
        target = cols[idx % len(cols)] if len(label_list) <= 7 else st
        if target.checkbox(item, key=k):
            out.append(item)
    return out


def classify_distance_bucket(dist_pct: float) -> str:
    if dist_pct <= 1.5:
        return "Near (<=1.5%)"
    if dist_pct <= 5.0:
        return "Near-Far (1.5-5%)"
    if dist_pct <= 12.0:
        return "Far (5-12%)"
    return "Distant (>12%)"


def classify_age_bucket(formed_ts: float, latest_ts: float) -> tuple[str, int]:
    age_days = max(0, int((latest_ts - formed_ts) // 86400))
    if age_days <= 2:
        return "Intraday/Recent (<=2d)", age_days
    if age_days <= 7:
        return "Weekly (2-7d)", age_days
    if age_days <= 30:
        return "Mid-Age (7-30d)", age_days
    return "Older (>30d)", age_days


def _clean_ohlc(raw_df: pd.DataFrame) -> pd.DataFrame:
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
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        df.index = df.index.tz_convert("Asia/Kolkata")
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
        df = _clean_ohlc(raw)
        if df.empty and cfg["fallback_interval"]:
            raw_fb = yf.download(
                yf_symbol,
                period=f"{fetch_days}d",
                interval=cfg["fallback_interval"],
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            df = _clean_ohlc(raw_fb)
        if df.empty:
            return pd.DataFrame(), f"{yf_symbol} ({interval_label}): डेटा मिळाला नाही"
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
        return (df, None) if not df.empty else (pd.DataFrame(), f"{yf_symbol} ({interval_label}): कँडल्स रिकाम्या आहेत")
    except Exception as exc:
        return pd.DataFrame(), f"{yf_symbol} ({interval_label}): {exc}"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Range"] = (df["High"] - df["Low"]).clip(lower=1e-9)
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["BodyRatio"] = df["Body"] / df["Range"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14, min_periods=1).mean()
    return df


def _base_legout_gap_info(base_row: pd.Series, out_row: pd.Series) -> tuple[bool, float, str]:
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    out_hi, out_lo = float(out_row["High"]), float(out_row["Low"])
    ref_price = max(abs(float(base_row["Close"])), 1e-9)
    if out_lo > b_hi:
        return True, round((out_lo - b_hi) / ref_price * 100.0, 2), "Gap Up"
    if out_hi < b_lo:
        return True, round((b_lo - out_hi) / ref_price * 100.0, 2), "Gap Down"
    return False, 0.0, "No Gap"


def _candles_connected(leg_in: pd.Series, base_row: pd.Series, out_row: pd.Series, max_legout_gap_pct: float = 15.0):
    in_lo, in_hi = float(leg_in["Low"]), float(leg_in["High"])
    b_lo, b_hi = float(base_row["Low"]), float(base_row["High"])
    tol_in = max(in_hi - in_lo, 1e-9) * 0.50
    if not ((b_lo <= in_hi + tol_in) and (b_hi >= in_lo - tol_in)):
        return False, False, 0.0, "No Gap"
    has_gap, gap_pct, gap_dir = _base_legout_gap_info(base_row, out_row)
    if max_legout_gap_pct > 0 and gap_pct > max_legout_gap_pct:
        return False, has_gap, gap_pct, gap_dir
    return True, has_gap, gap_pct, gap_dir


def _has_real_leg_in(df: pd.DataFrame, i: int, min_mult_over_prev: float = 1.35) -> bool:
    if i < 4:
        return False
    cur = df.iloc[i]
    cur_rng = float(cur["Range"])
    prev_avg = float(df["Range"].iloc[i - 4 : i].mean() or cur_rng)
    return cur_rng >= prev_avg * min_mult_over_prev


def _count_boring_before_out(df: pd.DataFrame, out_idx: int, base_tol: float) -> int:
    if out_idx <= 0:
        return 0
    ref_rng = float(df.iloc[max(0, out_idx - 1)]["Range"])
    count = 0
    for k in range(out_idx - 1, max(-1, out_idx - 8), -1):
        if float(df.iloc[k]["Range"]) <= max(ref_rng * float(base_tol), 1e-9):
            count += 1
        else:
            break
    return count


def is_strictly_untested(
    df: pd.DataFrame,
    out_end: int,
    is_demand: bool,
    proximal: float,
    distal: float,
    base_row: pd.Series | None = None,
    strict_full_1b: bool = True,
) -> bool:
    if out_end + 1 >= len(df):
        return True
    future = df.iloc[out_end + 1 :]
    if future.empty:
        return True
    z_top = max(float(proximal), float(distal))
    z_bot = min(float(proximal), float(distal))
    if strict_full_1b and base_row is not None:
        z_top = max(z_top, float(base_row["High"]))
        z_bot = min(z_bot, float(base_row["Low"]))
    eps = 1e-9
    if is_demand:
        return bool((future["Low"] > z_top + eps).all() and (future["Close"] > z_top + eps).all())
    return bool((future["High"] < z_bot - eps).all() and (future["Close"] < z_bot - eps).all())


def _has_white_area_alignment(leg_in_row: pd.Series, base_row: pd.Series, is_demand: bool) -> bool:
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    l_hi, l_lo = float(leg_in_row["High"]), float(leg_in_row["Low"])
    return (l_lo <= b_lo * 1.005 and b_hi <= l_hi * 1.005) if is_demand else (l_hi >= b_hi * 0.995 and b_lo >= l_lo * 0.995)


def scan_zones_for_df(
    df: pd.DataFrame,
    display_symbol: str,
    interval_label: str,
    base_tol: float,
    leg_out_min_mult: float,
    dist_limit_pct: float,
    ignore_dist: bool,
    allowed_types: list,
    allowed_patterns: list,
    validations: list,
    one_two_four_mult: float,
    use_body_proximal: bool = False,
    require_gap_in_legout: bool = False,
    max_legout_gap_pct: float = 15.0,
    strict_full_1b: bool = True,
    require_real_leg_in: bool = True,
    max_boring_run: int = 3,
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

    for i in range(4, len(df) - 2):
        leg_in = df.iloc[i]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue
        if require_real_leg_in and not _has_real_leg_in(df, i):
            continue

        avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or leg_in_rng)
        in_uw = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
        in_lw = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])

        if leg_in_rng < avg_rng * 1.15:
            continue
        if "Check wick in legin" in val_set and max(in_uw, in_lw) > leg_in_rng * 0.45:
            continue

        leg_in_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        prev_c = df.iloc[i - 1]
        if "Check Candle Behind Legin Covered" in val_set:
            if leg_in_bull and float(leg_in["Close"]) <= float(prev_c["High"]):
                continue
            if (not leg_in_bull) and float(leg_in["Close"]) >= float(prev_c["Low"]):
                continue

        b_pos, out_end = i + 1, i + 2
        base_row, out_row = df.iloc[b_pos], df.iloc[out_end]

        boring_run = _count_boring_before_out(df, out_end, half_limit)
        if boring_run > max_boring_run:
            continue

        ok_conn, has_gap, gap_pct, gap_dir = _candles_connected(
            leg_in, base_row, out_row, max_legout_gap_pct=max_legout_gap_pct
        )
        if not ok_conn or (require_gap_in_legout and not has_gap):
            continue

        base_hi, base_lo = float(base_row["High"]), float(base_row["Low"])
        if (base_hi - base_lo) <= 0 or (base_hi - base_lo) > leg_in_rng * half_limit:
            continue

        out_rng = float(out_row["Range"])
        if out_rng < leg_in_rng * float(leg_out_min_mult):
            continue
        if "Include TR > ATR" in val_set and not (float(out_row["TR"]) > float(out_row["ATR"])):
            continue

        out_open, out_close = float(out_row["Open"]), float(out_row["Close"])
        base_body_hi = max(float(base_row["Open"]), float(base_row["Close"]))
        base_body_lo = min(float(base_row["Open"]), float(base_row["Close"]))

        if out_close > out_open and (out_close >= base_hi or has_gap):
            ztype = "Scan Demand"
            pattern = "Demand (RBR)" if leg_in_bull else "Demand (DBR)"
            proximal = base_body_hi if use_body_proximal else base_hi
            distal = base_lo
            is_demand, move_dist = True, max(out_close - proximal, out_rng * 0.5)
        elif out_close < out_open and (out_close <= base_lo or has_gap):
            ztype = "Scan Supply"
            pattern = "Supply (DBD)" if not leg_in_bull else "Supply (RBD)"
            proximal = base_body_lo if use_body_proximal else base_lo
            distal = base_hi
            is_demand, move_dist = False, max(proximal - out_close, out_rng * 0.5)
        else:
            continue

        if "Check White Area in Zone" in val_set and not _has_white_area_alignment(leg_in, base_row, is_demand):
            continue
        if ztype not in allowed_types or pattern not in pat_set:
            continue
        if not is_strictly_untested(df, out_end, is_demand, proximal, distal, base_row=base_row, strict_full_1b=strict_full_1b):
            continue

        z_top, z_bot = max(proximal, distal), min(proximal, distal)
        if "Include legout covered check" in val_set:
            post_slice = df.iloc[out_end + 1 :]
            if not post_slice.empty:
                if is_demand and (float(post_slice["Low"].min()) <= z_top or float(post_slice["Close"].min()) <= z_top):
                    continue
                if (not is_demand) and (float(post_slice["High"].max()) >= z_bot or float(post_slice["Close"].max()) >= z_bot):
                    continue

        risk = max(abs(proximal - distal), 1e-6)
        rr_ratio = move_dist / risk
        if "Include one two ka four check" in val_set and rr_ratio < one_two_four_mult:
            continue

        dist_pct = abs(current_price - proximal) / current_price * 100.0
        if (not ignore_dist) and dist_pct > dist_limit_pct:
            continue

        leg_ratio = out_rng / leg_in_rng
        score = round(min(leg_in_rng / max(avg_rng, 1e-9), 2.0) * 20 + min(leg_ratio, 3.0) * 20 + min(rr_ratio, 5.0) * 8, 1)
        quality = "Strong" if (leg_ratio >= 1.25 and rr_ratio >= 2.0) else "Good"
        formed_ts = float(df.index[out_end].timestamp())
        age_bucket, age_days = classify_age_bucket(formed_ts, latest_ts)

        results.append(
            {
                "Symbol": display_symbol,
                "TF": interval_label,
                "Type": "Demand" if is_demand else "Supply",
                "Pattern": pattern,
                "Quality": quality,
                "Score": score,
                "BoringRun": boring_run,
                "Status": "Untested Fresh",
                "OutGap": "Yes" if has_gap else "No",
                "GapDir": gap_dir,
                "Gap %": gap_pct,
                "Bucket": classify_distance_bucket(dist_pct),
                "Timing": age_bucket,
                "Age (d)": age_days,
                "Entry": round(proximal, 2),
                "Distal": round(distal, 2),
                "CMP": round(current_price, 2),
                "Dist %": round(dist_pct, 2),
                "leg_in_pos": i,
                "base_start_pos": b_pos,
                "leg_out_pos": out_end,
                "formed_ts": formed_ts,
                "formed_time": df.index[out_end].strftime("%Y-%m-%d %H:%M"),
            }
        )

    seen, unique_results = set(), []
    for item in sorted(results, key=lambda x: x["Score"], reverse=True):
        key = (item["Symbol"], item["TF"], item["Type"], item["leg_in_pos"], item["base_start_pos"])
        if key not in seen:
            seen.add(key)
            unique_results.append(item)
    return unique_results
