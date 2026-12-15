import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Supply & Demand Zone Scanner", layout="wide")
st.title("📊 Supply & Demand Zone Scanner")

DEFAULT_GROUPS = {
    "Nifty Top": [
        "NSE:RELIANCE",
        "NSE:TCS",
        "NSE:HDFCBANK",
        "NSE:ICICIBANK",
        "NSE:INFY",
        "NSE:BHARTIARTL",
        "NSE:ITC",
        "NSE:SBIN",
        "NSE:LT",
        "NSE:AXISBANK",
    ],
    "Banking & Auto": [
        "NSE:HDFCBANK",
        "NSE:ICICIBANK",
        "NSE:SBIN",
        "NSE:AXISBANK",
        "NSE:KOTAKBANK",
        "NSE:MARUTI",
        "NSE:M&M",
        "NSE:BAJAJ-AUTO",
    ],
}

INTERVAL_MAP = {
    "3 Minutes (3m)": ("3m", 30),
    "5 Minutes (5m)": ("5m", 60),
    "15 Minutes (15m)": ("15m", 60),
    "30 Minutes (30m)": ("30m", 60),
    "60 Minutes (1h)": ("60m", 365),
    "Daily (1d)": ("1d", 730),
}


def to_yf_ticker(sym: str) -> str:
  s = sym.strip().upper()
  if s.startswith("NSE:"):
    return s.replace("NSE:", "") + ".NS"
  if s.startswith("BSE:"):
    return s.replace("BSE:", "") + ".BO"
  if not s.endswith(".NS") and not s.endswith(".BO"):
    return s + ".NS"
  return s


@st.cache_data(ttl=300, show_spinner=False)
def fetch_interval_data(yf_sym: str, interval: str, days: int) -> pd.DataFrame:
  try:
    df = yf.download(
        tickers=yf_sym,
        period=f"{days}d",
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if df is None or df.empty:
      return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    return df
  except Exception:
    return pd.DataFrame()


def prepare_df(raw_df: pd.DataFrame) -> pd.DataFrame:
  if raw_df is None or raw_df.empty:
    return pd.DataFrame()
  df = raw_df.copy()
  req = ["Open", "High", "Low", "Close"]
  if not all(col in df.columns for col in req):
    return pd.DataFrame()
  df = df.dropna(subset=req).copy()
  for col in req:
    df[col] = pd.to_numeric(df[col], errors="coerce")
  df = df.dropna(subset=req).copy()
  if df.empty:
    return pd.DataFrame()
  df = df[~df.index.duplicated(keep="last")].sort_index()
  return df


def is_green(row) -> bool:
  return float(row["Close"]) > float(row["Open"])


def is_red(row) -> bool:
  return float(row["Close"]) < float(row["Open"])


def candle_range(row) -> float:
  return max(float(row["High"]) - float(row["Low"]), 1e-9)


def candle_body(row) -> float:
  return abs(float(row["Close"]) - float(row["Open"]))
