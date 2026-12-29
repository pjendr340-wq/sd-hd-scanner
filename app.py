from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from Sd_engine import clean_ohlc_ist, resample_ohlc_ist, scan_ravi_sd_zones

st.set_page_config(page_title="Ravi R. Kumar S&D Scanner", layout="wide")
st.title("Ravi R. Kumar S&D Scanner — 1s Zone View")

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
ALL_TFS = ["3m", "5m", "10m", "15m", "30m", "1h", "2h", "1d"]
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
        src_interval = "1d"
        period = "max" if days >= 730 else f"{max(days, 60)}d"
    elif tf in {"3m", "5m", "10m"}:
        src_interval, period = "5m", f"{min(days, 59)}d"
    elif tf in {"15m", "30m"}:
        src_interval, period = "15m", f"{min(days, 59)}d"
    else:
        src_interval = "60m"
        period = "730d" if days >= 365 else f"{days}d"
    try:
        raw = yf.download(
            yf_sym,
            period=period,
            interval=src_interval,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()
    cleaned = clean_ohlc_ist(raw, is_daily=(tf == "1d"))
    if cleaned.empty or tf == src_interval or tf == "1d":
        return cleaned
    return resample_ohlc_ist(cleaned, tf)


def build_chart(df: pd.DataFrame, z: dict) -> go.Figure:
    in_pos = int(z.get("leg_in_pos", 0))
    base_pos = int(z.get("base_start_pos", max(0, in_pos + 1)))
    start_i = max(0, in_pos - 18)
    end_i = min(len(df), base_pos + 22)
    sub = df.iloc[start_i:end_i].copy().reset_index(drop=True)

    x_base = max(0, min(len(sub) - 1, base_pos - start_i))
    entry = float(z["Entry"])
    distal = float(z["Distal"])
    is_demand = z.get("Type") == "Demand"
    line_col = "#16a34a" if is_demand else "#dc2626"
    fill_col = "rgba(22, 163, 74, 0.22)" if is_demand else "rgba(220, 38, 38, 0.22)"

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=list(range(len(sub))),
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                increasing_line_color="#22c55e",
                decreasing_line_color="#ef4444",
                showlegend=False,
            )
        ]
    )
    fig.add_shape(
        type="rect",
        x0=x_base - 0.4,
        x1=len(sub) - 0.5,
        y0=min(entry, distal),
        y1=max(entry, distal),
        fillcolor=fill_col,
        line=dict(color=line_col, width=1.4),
    )
    fig.add_hline(y=entry, line_dash="solid", line_width=2.0, line_color=line_col)
    fig.add_hline(y=distal, line_dash="dot", line_width=1.2, line_color="#94a3b8")

    sym_short = str(z["Symbol"]).split(":")[-1]
    fig.update_layout(
        title=dict(
            text=f"{sym_short} {z['TF']} {z['Grade']} E:{entry:.1f} SL:{distal:.1f}",
            x=0.01,
            font=dict(size=12),
        ),
        xaxis_rangeslider_visible=False,
        margin=dict(l=6, r=6, t=38, b=6),
        height=420,
    )
    return fig


st.session_state.setdefault("zones", [])
st.session_state.setdefault("dfs", {})
st.session_state.setdefault("scan_meta", "")

for label in VALIDATION_OPTIONS:
    st.session_state.setdefault(
        f"chk_{label}",
        label
        in {
            "Check White Area in Zone",
            "Check Legout formation",
            "Check wick in legin",
            "Include TR > ATR",
            "Include legout covered check",
        },
    )


def _apply_select_all():
    val = bool(st.session_state.get("chk_Select All", False))
    for label in VALIDATION_OPTIONS:
        st.session_state[f"chk_{label}"] = False if (val and label == "Include 3 legout only") else val


with st.sidebar:
    wl_choice = st.radio("Symbol List", ["Nifty 50", "Nifty Next 50"], index=0)
    status_filter = st.multiselect(
        "Zone Status",
        ["Untested", "Tested", "Broken"],
        default=["Untested", "Tested"],
    )
    max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=2, value=1)
    use_dist_filter = st.checkbox("CMP Distance Filter (खूप दूरचे झोन वगळा)", value=True)
    dist_limit_pct = st.number_input(
        "Current price to zone entry price distance in %",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        disabled=not use_dist_filter,
    )
    deep_history = st.checkbox("Deep History (शक्य तेवढे जुने झोन)", value=True)
    tfs = st.multiselect("Select Time Intervals", ALL_TFS, default=["1d"])
    zone_types = st.multiselect("Select Zone Types", ["Demand", "Supply"], default=["Demand", "Supply"])
    with st.expander("Select Validation Types", expanded=True):
        st.checkbox("Select All", key="chk_Select All", on_change=_apply_select_all)
        validations = [label for label in VALIDATION_OPTIONS if st.checkbox(label, key=f"chk_{label}")]
    days = st.slider("Select Scan period days", min_value=15, max_value=3650, value=3650 if deep_history else 365)
    include_chart = st.checkbox("Include chart", value=True)
    preset_mode = st.selectbox("Validation Mode", ["Strict", "Relaxed"], index=0)
    run_btn = st.button("Scan Now", type="primary", use_container_width=True)

if run_btn:
    st.session_state["scan_clicks"] = int(st.session_state.get("scan_clicks", 0)) + 1
    syms = [s.strip().upper() for s in WATCHLISTS[wl_choice].split(",") if s.strip()]
    active_tfs = tfs or ["1d"]
    tasks = [(s, tf) for s in syms for tf in active_tfs]
    allowed_patterns = [
        p
        for p in ALL_PATTERNS
        if ("Demand" in zone_types and p.startswith("Demand"))
        or ("Supply" in zone_types and p.startswith("Supply"))
    ]
    base_tol = 0.60 if preset_mode == "Relaxed" else 0.45
    found, dfs, errs = [], {}, 0

    status_box = st.empty()
    bar = st.progress(0.0)
    status_box.info(f"Click #{st.session_state['scan_clicks']} — Scanning {len(tasks)} tasks...")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(fetch_ohlc, s, tf, days): (s, tf) for s, tf in tasks}
            done = 0
            for fut in as_completed(futs, timeout=240):
                s, tf = futs[fut]
                done += 1
                bar.progress(min(done / max(len(tasks), 1), 1.0))
                status_box.caption(f"{done}/{len(tasks)}: {s} ({tf}) | Errors: {errs}")
                try:
                    df = fut.result(timeout=25)
                except Exception:
                    errs += 1
                    continue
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
                    z["_key"] = key
                    found.append(z)
    except Exception as e:
        st.error(f"Scan error: {e}")
    finally:
        bar.empty()
        status_box.empty()

    st.session_state["zones"] = found
    st.session_state["dfs"] = dfs
    st.session_state["scan_meta"] = (
        f"Click #{st.session_state['scan_clicks']} | List: {wl_choice} | "
        f"Checked: {len(tasks)} | Empty/Errors: {errs} | Zones: {len(found)}"
    )

if st.session_state["scan_meta"]:
    st.caption(st.session_state["scan_meta"])

active_statuses = set(status_filter or ["Untested", "Tested", "Broken"])
zones = [z for z in st.session_state["zones"] if z.get("Fresh") in active_statuses]
dfs = st.session_state["dfs"]

if not zones:
    st.info("Scan Now दाबा (किंवा Zone Status / Strict ऐवजी Relaxed / CMP Distance Filter तपासा).")
else:
    top = zones[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Grade", top["Grade"])
    c2.metric("Entry", f"{top['Entry']:.2f}")
    c3.metric("SL / Distal", f"{top['Distal']:.2f}")
    c4.metric("Volume", f"{top['VolRatio']}x")
    c5.metric("Dist %", f"{top['Dist %']:.2f}%")
    cols = [
        "Grade",
        "Symbol",
        "TF",
        "Fresh",
        "Era",
        "AgeDays",
        "BaseCandles",
        "LegOuts",
        "OutVsIn",
        "Type",
        "Pattern",
        "VolRatio",
        "TRRatio",
        "RR",
        "Entry",
        "Distal",
        "CMP",
        "Dist %",
        "formed_time",
    ]
    avail_cols = [c for c in cols if c in zones[0]]
    st.dataframe(pd.DataFrame(zones)[avail_cols], use_container_width=True)
    if include_chart:
        labels = [
            f"{z['Symbol']} | {z['TF']} | {z['Fresh']} | {z['Grade']} | Entry {z['Entry']}"
            for z in zones
        ]
        sel = st.selectbox("Chart निवडा", range(len(labels)), format_func=lambda i: labels[i])
        st.plotly_chart(
            build_chart(dfs[zones[sel]["_key"]], zones[sel]),
            use_container_width=True,
            config={"displayModeBar": False},
        )
