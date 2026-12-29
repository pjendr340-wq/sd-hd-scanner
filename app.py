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
