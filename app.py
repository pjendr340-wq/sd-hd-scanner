from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from Sd_engine import clean_ohlc_ist, scan_ravi_sd_zones

st.set_page_config(page_title="Ravi R. Kumar S&D Scanner", layout="wide")
st.title("Ravi R. Kumar S&D Scanner — 3s Decision View")

NIFTY_50 = (
    "NSE:RELIANCE, NSE:HDFCBANK, NSE:ICICIBANK, NSE:BHARTIARTL, NSE:TCS, NSE:INFY, NSE:ITC, NSE:LT, "
    "NSE:SBIN, NSE:AXISBANK, NSE:KOTAKBANK, NSE:M&M, NSE:SUNPHARMA, NSE:HINDUNILVR, NSE:BAJFINANCE, "
    "NSE:MARUTI, NSE:HCLTECH, NSE:NTPC, NSE:POWERGRID, NSE:TITAN, NSE:ULTRACEMCO, NSE:ADANIENT, "
    "NSE:ADANIPORTS, NSE:COALINDIA, NSE:ONGC, NSE:ASIANPAINT, NSE:WIPRO, NSE:TECHM, NSE:TRENT, "
    "NSE:BEL, NSE:JSWSTEEL, NSE:TATASTEEL, NSE:HINDALCO, NSE:INDUSINDBK, NSE:BAJAJFINSV, NSE:GRASIM, "
    "NSE:CIPLA, NSE:DRREDDY, NSE:EICHERMOT, NSE:APOLLOHOSP, NSE:NESTLEIND, NSE:SBILIFE, NSE:HDFCLIFE, "
    "NSE:SHRIRAMFIN, NSE:HEROMOTOCO, NSE:BPCL, NSE:TATACONSUM, NSE:JIOFIN, NSE:ETERNAL"
)

NIFTY_NEXT_50 = (
    "NSE:HAL, NSE:IOC, NSE:VEDL, NSE:VBL, NSE:TVSMOTOR, NSE:DLF, NSE:SIEMENS, NSE:ABB, "
    "NSE:CGPOWER, NSE:BANKBARODA, NSE:PNB, NSE:CANBK, NSE:GAIL, NSE:PFC, NSE:RECLTD, NSE:NHPC, "
    "NSE:IRCTC, NSE:ZOMATO, NSE:DMART, NSE:LODHA, NSE:GODREJCP, NSE:DABUR, NSE:MARICO, NSE:HAVELLS, "
    "NSE:PIDILITIND, NSE:BOSCHLTD, NSE:MOTHERSON, NSE:BHEL, NSE:INDIGO, NSE:NAUKRI, NSE:CHOLAFIN, "
    "NSE:ICICIPRULI, NSE:SBICARD, NSE:AMBUJACEM, NSE:SHREECEM, NSE:ACC, NSE:JINDALSTEL, NSE:HINDZINC, "
    "NSE:TORNTPOWER, NSE:ADANIGREEN, NSE:ADANIPOWER, NSE:ATGL, NSE:SUZLON, NSE:POLICYBZR, NSE:NYKAA, "
    "NSE:UNITDSPR, NSE:COLPAL, NSE:BAJAJHLDNG, NSE:GMRIRINFRA"
)

WATCHLISTS = {"Nifty 50": NIFTY_50, "Nifty Next 50": NIFTY_NEXT_50}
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
    "Include Volume Spike",
]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlc(sym: str, tf: str, days: int) -> pd.DataFrame:
    clean = sym.strip().upper().split(":")[-1]
    yf_sym = clean if clean.endswith(".NS") else f"{clean}.NS"
    if tf == "1d":
        interval, period = "1d", ("max" if days >= 365 else f"{max(days, 60)}d")
    elif tf == "15m":
        interval, period = "15m", f"{min(days, 59)}d"
    else:
        interval, period = "60m", ("730d" if days >= 365 else f"{days}d")
    try:
        raw = yf.download(yf_sym, period=period, interval=interval, progress=False, auto_adjust=False, threads=False)
    except Exception:
        return pd.DataFrame()
    return clean_ohlc_ist(raw, is_daily=(tf == "1d"))


def build_chart(df: pd.DataFrame, z: dict) -> go.Figure:
    in_pos, out_pos = int(z["leg_in_pos"]), int(z["leg_out_pos"])
    sub = df.iloc[max(0, in_pos - 4) : min(len(df), out_pos + 15)].copy()
    entry, distal = float(z["Entry"]), float(z["Distal"])
    fig = go.Figure(
        data=[go.Candlestick(x=list(range(len(sub))), open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"])]
    )
    fig.add_hline(y=entry, line_dash="dash", line_width=2, line_color="#15803d" if z["Type"] == "Demand" else "#b91c1c")
    fig.add_hline(y=distal, line_dash="dot", line_width=1.5, line_color="#334155")
    fig.update_layout(title=f"{z['Symbol']} ({z['TF']}) | {z['Grade']} | Entry {entry:.2f} | SL {distal:.2f}", xaxis_rangeslider_visible=False, height=440)
    return fig
st.session_state.setdefault("zones", [])
st.session_state.setdefault("dfs", {})
st.session_state.setdefault("scan_meta", "")

for label in VALIDATION_OPTIONS:
    st.session_state.setdefault(
        f"chk_{label}",
        label in {"Check White Area in Zone", "Check Legout formation", "Include TR > ATR", "Include legout covered check"},
    )


def _apply_select_all():
    val = bool(st.session_state.get("chk_Select All", False))
    for label in VALIDATION_OPTIONS:
        st.session_state[f"chk_{label}"] = False if (val and label == "Include 3 legout only") else val


with st.sidebar:
    wl_choice = st.radio("Symbol List", ["Nifty 50", "Nifty Next 50"], index=0)
    max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=2, value=1)
    use_dist_filter = st.checkbox("CMP Distance Filter (खूप दूरचे झोन वगळा)", value=True)
    dist_limit_pct = st.number_input(
        "Current price to zone entry price distance in %",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        disabled=not use_dist_filter,
    )
    deep_history = st.checkbox("Deep History (शक्य तेवढे जुने Untested झोन)", value=True)
    tfs = st.multiselect("Select Time Intervals", ["15m", "1h", "1d"], default=["1d"])
    zone_types = st.multiselect("Select Zone Types", ["Demand", "Supply"], default=["Demand", "Supply"])
    with st.expander("Select Validation Types", expanded=True):
        st.checkbox("Select All", key="chk_Select All", on_change=_apply_select_all)
        validations = [label for label in VALIDATION_OPTIONS if st.checkbox(label, key=f"chk_{label}")]
    days = st.slider("Select Scan period days", min_value=15, max_value=365, value=365 if deep_history else 90)
    include_chart = st.checkbox("Include chart", value=True)
    preset_mode = st.selectbox("Validation Mode", ["Strict", "Relaxed"], index=0)
    run_btn = st.button("Scan Now", type="primary", use_container_width=True)

if run_btn:
    syms = [s.strip().upper() for s in WATCHLISTS[wl_choice].split(",") if s.strip()]
    active_tfs = tfs or ["1d"]
    tasks = [(s, tf) for s in syms for tf in active_tfs]
    allowed_patterns = [p for p in ALL_PATTERNS if ("Demand" in zone_types and p.startswith("Demand")) or ("Supply" in zone_types and p.startswith("Supply"))]
    base_tol = 0.65 if preset_mode == "Relaxed" else 0.50
    found, dfs, errs = [], {}, 0
    bar = st.progress(0.0, text="Scanning...")

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_ohlc, s, tf, days): (s, tf) for s, tf in tasks}
        done = 0
        for fut in as_completed(futs):
            s, tf = futs[fut]
            done += 1
            bar.progress(min(done / max(len(tasks), 1), 1.0), text=f"{done}/{len(tasks)}: {s} ({tf})")
            df = fut.result()
            if df is None or df.empty:
                errs += 1
                continue
            key = f"{s}|{tf}"
            dfs[key] = df
            for z in scan_ravi_sd_zones(
                df,
                s,
                tf,
                validations,
                allowed_patterns,
                max_base_candles=int(max_base_candles),
                base_tol=base_tol,
                dist_limit_pct=float(dist_limit_pct),
                use_dist_filter=bool(use_dist_filter),
                preset_mode=preset_mode,
            ):
                if z.get("Fresh") != "Untested":
                    continue
                z["_key"] = key
                found.append(z)
    bar.empty()
    st.session_state["zones"], st.session_state["dfs"] = found, dfs
    st.session_state["scan_meta"] = f"List: {wl_choice} | Checked: {len(tasks)} | Empty/Errors: {errs} | Zones: {len(found)}"

if st.session_state["scan_meta"]:
    st.caption(st.session_state["scan_meta"])

zones = [z for z in st.session_state["zones"] if z.get("Fresh") == "Untested"]
dfs = st.session_state["dfs"]
if not zones:
    st.info("Scan Now दाबा (किंवा CMP Distance Filter OFF किंवा Validation Mode: Relaxed करून पहा).")
else:
    top = zones[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Grade", top["Grade"])
    c2.metric("Entry", f"{top['Entry']:.2f}")
    c3.metric("SL / Distal", f"{top['Distal']:.2f}")
    c4.metric("Volume", f"{top['VolRatio']}x")
    c5.metric("Dist %", f"{top['Dist %']:.2f}%")
    cols = [
        "Grade", "Symbol", "TF", "Fresh", "Era", "AgeDays",
        "BaseCandles", "LegOuts", "Type", "Pattern",
        "VolRatio", "TRRatio", "RR", "Entry", "Distal", "CMP", "Dist %", "formed_time",
    ]
    st.dataframe(pd.DataFrame(zones)[cols], use_container_width=True)
    if include_chart:
        labels = [f"{z['Symbol']} | {z['TF']} | {z['Grade']} | Entry {z['Entry']}" for z in zones]
        sel = st.selectbox("Chart निवडा", range(len(labels)), format_func=lambda i: labels[i])
        st.plotly_chart(build_chart(dfs[zones[sel]["_key"]], zones[sel]), use_container_width=True)
