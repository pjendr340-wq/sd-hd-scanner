import datetime as dt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="S&D Zone Scanner",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #ffffff; color: #111827; }
        .block-container { padding-top: 1rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESET_SYMBOLS = [
    "NSE:RELIANCE",
    "NSE:TCS",
    "NSE:HDFCBANK",
    "NSE:INFY",
    "NSE:ICICIBANK",
    "NSE:SBIN",
    "NSE:BHARTIARTL",
    "NSE:ITC",
    "NSE:LT",
    "NSE:AXISBANK",
]

TF_TO_MINUTES = {
    "1m": 1,
    "2m": 2,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "120m": 120,
}


def to_yf_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.startswith("NSE:"):
        s = s.replace("NSE:", "", 1)
    if not s.endswith(".NS") and not s.startswith("^"):
        s = f"{s}.NS"
    return s


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns={c: str(c).title() for c in out.columns})
    req = ["Open", "High", "Low", "Close"]
    if not all(c in out.columns for c in req):
        return pd.DataFrame()
    for c in req:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=req)
    out = out[(out["High"] >= out["Low"]) & (out["Close"] > 0)]
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    out["Range"] = out["High"] - out["Low"]
    out["Body"] = (out["Close"] - out["Open"]).abs()
    return out


def resample_ohlc(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    minutes = TF_TO_MINUTES.get(tf, 15)
    if minutes == 1:
        return clean_ohlc(df)
    rule = f"{minutes}min"
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    res = df.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
    return clean_ohlc(res)


@st.cache_data(ttl=180, show_spinner=False)
def fetch_data(symbol: str, tf: str, period: str = "15d") -> pd.DataFrame:
    yf_sym = to_yf_symbol(symbol)
    raw_interval = "1m" if TF_TO_MINUTES.get(tf, 15) <= 5 else "5m"
    if tf in ("60m", "120m"):
        raw_interval = "60m"
    df = yf.download(
        tickers=yf_sym,
        period=period,
        interval=raw_interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    cleaned = clean_ohlc(df)
    if cleaned.empty:
        return cleaned
    return resample_ohlc(cleaned, tf)


def evaluate_mitigation(df: pd.DataFrame, leg_out_pos: int, zone_type: str, distal: float, proximal: float) -> str:
    future = df.iloc[leg_out_pos + 1 :]
    if future.empty:
        return "Fresh Zone"

    touched = False
    if zone_type == "Demand":
        for _, row in future.iterrows():
            low = float(row["Low"])
            high = float(row["High"])
            if low <= proximal:
                touched = True
            if touched and low < distal:
                return "Stoploss"
            if touched and high >= proximal + (proximal - distal) * 2:
                return "Target"
        return "Tested" if touched else "Fresh Zone"
    else:
        for _, row in future.iterrows():
            low = float(row["Low"])
            high = float(row["High"])
            if high >= proximal:
                touched = True
            if touched and high > distal:
                return "Stoploss"
            if touched and low <= proximal - (distal - proximal) * 2:
                return "Target"
        return "Tested" if touched else "Fresh Zone"


def scan_zones_for_df(df: pd.DataFrame, symbol: str, tf: str, max_bases: int = 3) -> list[dict]:
    zones: list[dict] = []
    if df is None or len(df) < max_bases + 4:
        return zones

    n = len(df)
    for i in range(0, n - max_bases - 2):
        leg_in = df.iloc[i]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        for b_count in range(1, max_bases + 1):
            base_start = i + 1
            base_end = base_start + b_count
            leg_out_pos = base_end
            if leg_out_pos >= n:
                continue

            # Boring Base: High-Low range <= 0.75 * Leg-In range (body ignored)
            base_slice = df.iloc[base_start:base_end]
            if len(base_slice) != b_count or (base_slice["Range"] > leg_in_rng * 0.75).any():
                continue

            # Leg-Out: High-Low range strictly > Leg-In range (body ignored)
            leg_out = df.iloc[leg_out_pos]
            leg_out_rng = float(leg_out["Range"])
            if leg_out_rng <= 0 or leg_out_rng <= leg_in_rng:
                continue

            base_high = float(base_slice["High"].max())
            base_low = float(base_slice["Low"].min())
            leg_out_close = float(leg_out["Close"])
            leg_out_open = float(leg_out["Open"])
            leg_in_close = float(leg_in["Close"])
            leg_in_open = float(leg_in["Open"])

            is_bull_leg_in = leg_in_close >= leg_in_open
            is_bull_leg_out = leg_out_close > leg_out_open
            is_bear_leg_out = leg_out_close < leg_out_open

            if is_bull_leg_out:
                zone_type = "Demand"
                pattern = "RBR" if is_bull_leg_in else "DBR"
                proximal = base_high
                distal = min(base_low, float(leg_out["Low"]))
            elif is_bear_leg_out:
                zone_type = "Supply"
                pattern = "DBD" if not is_bull_leg_in else "RBD"
                proximal = base_low
                distal = max(base_high, float(leg_out["High"]))
            else:
                continue

            status = evaluate_mitigation(df, leg_out_pos, zone_type, distal, proximal)
            zones.append(
                {
                    "Symbol": symbol,
                    "TF": tf,
                    "Type": zone_type,
                    "Pattern": pattern,
                    "Status": status,
                    "Proximal": round(proximal, 2),
                    "Distal": round(distal, 2),
                    "leg_in_pos": i,
                    "base_start": base_start,
                    "base_end": base_end - 1,
                    "leg_out_pos": leg_out_pos,
                    "formed_time": df.index[leg_out_pos],
                }
            )
    return zones
