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
            yf_sym, period=period, interval=src_interval,
            progress=False, auto_adjust=False, threads=False,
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
    start_i = max(0, in_pos - 22)
    end_i = min(len(df), base_pos + 20)
    sub = df.iloc[start_i:end_i].copy().reset_index(drop=True)

    x_base = max(0, base_pos - start_i)
    entry, distal = float(z["Entry"]), float(z["Distal"])
    is_demand = z.get("Type") == "Demand"
    line_col = "#16a34a" if is_demand else "#dc2626"
    fill_col = "rgba(22, 163, 74, 0.22)" if is_demand else "rgba(220, 38, 38, 0.22)"

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=list(range(len(sub))),
                open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
                increasing_line_color="#22c55e", decreasing_line_color="#ef4444", showlegend=False,
            )
        ]
    )
    fig.add_shape(
        type="rect", x0=x_base - 0.5, x1=len(sub) - 0.5,
        y0=min(entry, distal), y1=max(entry, distal),
        fillcolor=fill_col, line=dict(color=line_col, width=1.4),
    )
    fig.add_hline(y=entry, line_dash="solid", line_width=2.0, line_color=line_col)
    fig.add_hline(y=distal, line_dash="dot", line_width=1.2, line_color="#94a3b8")
    fig.update_layout(
        title=f"{z['Symbol']} ({z['TF']}) | {z['Grade']} | Entry {entry:.2f} | SL {distal:.2f}",
        xaxis_rangeslider_visible=False, margin=dict(l=8, r=8, t=42, b=8), height=440,
    )
    return fig
