from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from Sd_engine import clean_ohlc_ist, scan_ravi_sd_zones

st.set_page_config(page_title="Ravi R. Kumar S&D Scanner", layout="wide")
st.title("Ravi R. Kumar S&D Scanner — Volume + Full Validation")

TOP_15_CORE = (
    "NSE:RELIANCE, NSE:HDFCBANK, NSE:ICICIBANK, NSE:SBIN, NSE:BHARTIARTL, NSE:TCS, NSE:INFY, NSE:ITC,"
    " NSE:LT, NSE:AXISBANK, NSE:KOTAKBANK, NSE:M&M, NSE:SUNPHARMA, NSE:NTPC, NSE:POWERGRID"
)
ALL_PATTERNS = ["Demand (DBR)", "Demand (RBR)", "Supply (RBD)", "Supply (DBD)"]
ALL_VALIDATIONS = [
    "Include Volume Spike",
    "Check Candle Behind Legin Covered",
    "Check White Area in Zone",
    "Check Legout formation",
    "Check wick in legin",
    "Include TR > ATR",
    "Include legout covered check",
    "Include one two ka four check",
]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlc(sym: str, tf: str, days: int) -> pd.DataFrame:
    clean = sym.strip().upper().split(":")[-1]
    yf_sym = clean if clean.startswith("^") or clean.endswith(".NS") else f"{clean}.NS"
    interval = "60m" if tf in ("1h", "2h") else "15m"
    raw = yf.download(
        yf_sym,
        period=f"{days}d",
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    df = clean_ohlc_ist(raw)
    if not df.empty and tf == "2h":
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in df.columns:
            agg["Volume"] = "sum"
        df = (
            df.resample("120min", offset="15min", label="left", closed="left")
            .agg(agg)
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
    return df


def build_chart(df: pd.DataFrame, z: dict) -> go.Figure:
    in_pos, b_pos, out_pos = int(z["leg_in_pos"]), int(z["base_start_pos"]), int(z["leg_out_pos"])
    start, end = max(0, in_pos - 4), min(len(df), out_pos + 14)
    sub = df.iloc[start:end].copy()
    entry, distal = float(z["Entry"]), float(z["Distal"])
    is_dem = z["Type"] == "Demand"

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=list(range(len(sub))),
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                name="Price",
            )
        ]
    )
    fig.add_hline(
        y=entry,
        line_dash="dash",
        line_width=2,
        line_color="#15803d" if is_dem else "#b91c1c",
    )
    fig.add_annotation(
        xref="paper",
        x=0.02,
        y=entry,
        text=f"Entry: {entry:.2f}",
        showarrow=False,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.92)",
    )
    fig.update_layout(
        title=f"{z['Symbol']} ({z['TF']}) | {z['Grade']} | Vol {z['VolRatio']}x | Entry {entry:.2f}",
        xaxis_rangeslider_visible=False,
        height=460,
    )
    return fig
with st.sidebar:
    syms_txt = st.text_area("Symbols", value=TOP_15_CORE, height=90)
    tfs = st.multiselect("Timeframes", ["1h", "15m", "2h"], default=["1h", "15m"])
    days = st.slider("Lookback Days", 5, 60, 25)
    min_vol = st.slider("Min Volume Spike (x)", 1.0, 3.0, 1.35, 0.05)
    preset_mode = st.selectbox("Mode", ["Strict", "Relaxed"], index=0)
    patterns = st.multiselect("Patterns", ALL_PATTERNS, default=ALL_PATTERNS)
    validations = st.multiselect("Validations", ALL_VALIDATIONS, default=ALL_VALIDATIONS)
    run_btn = st.button("Scan Now", type="primary")

st.session_state.setdefault("zones", [])
st.session_state.setdefault("dfs", {})

if run_btn:
    syms = [s.strip() for s in syms_txt.replace("\n", ",").split(",") if s.strip()]
    tasks = [(s, tf) for s in syms for tf in (tfs or ["1h"])]
    found, dfs = [], {}

    with st.spinner("Scanning Ravi R. Kumar zones..."):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(fetch_ohlc, s, tf, days): (s, tf) for s, tf in tasks}
            for fut in as_completed(futs):
                s, tf = futs[fut]
                df = fut.result()
                if df.empty:
                    continue
                key = f"{s}|{tf}"
                dfs[key] = df
                z_list = scan_ravi_sd_zones(
                    df=df,
                    symbol=s,
                    tf=tf,
                    validations=validations,
                    allowed_patterns=patterns,
                    min_vol_ratio=min_vol,
                    preset_mode=preset_mode,
                )
                for z in z_list:
                    z["_key"] = key
                    found.append(z)

    st.session_state["zones"], st.session_state["dfs"] = found, dfs

zones, dfs = st.session_state["zones"], st.session_state["dfs"]
if not zones:
    st.info("Scan Now दाबा किंवा Mode/Validations तपासा.")
else:
    top = zones[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grade", top["Grade"])
    c2.metric("Entry", f"{top['Entry']:.2f}")
    c3.metric("SL / Distal", f"{top['Distal']:.2f}")
    c4.metric("Volume", f"{top['VolRatio']}x")

    show_cols = [c for c in ["Grade", "Symbol", "TF", "Fresh", "Type", "Pattern", "VolRatio", "RR", "Entry", "Distal", "CMP", "formed_time"] if c in zones[0]]
    st.dataframe(pd.DataFrame(zones)[show_cols], use_container_width=True)

    labels = [
        f"{z['Symbol']} | {z['TF']} | {z['Grade']} | {z['Pattern']} | Entry {z['Entry']}"
        for z in zones
    ]
    sel = st.selectbox("Chart साठी झोन निवडा", range(len(labels)), format_func=lambda i: labels[i])
    df_sel = dfs.get(zones[sel]["_key"])
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(build_chart(df_sel, zones[sel]), use_container_width=True)
