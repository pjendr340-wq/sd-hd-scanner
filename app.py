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
def validate_sd_zone(
    df: pd.DataFrame,
    idx: int,
    zone_type: str,
    require_unmitigated: bool,
    min_leg_out_mult: float,
    max_base_range_ratio: float,
):
  if idx < 1 or idx >= len(df) - 1:
    return None

  leg_in = df.iloc[idx - 1]
  base = df.iloc[idx]
  leg_out = df.iloc[idx + 1]

  r_in = candle_range(leg_in)
  r_base = candle_range(base)
  r_out = candle_range(leg_out)
  b_base = candle_body(base)

  if r_base >= r_in * max_base_range_ratio:
    return None
  if r_base >= r_out * max_base_range_ratio:
    return None
  if b_base > r_base * 0.75:
    return None
  if r_out < r_in * min_leg_out_mult:
    return None

  if zone_type == "Demand":
    if not is_green(leg_out):
      return None
    if not (is_green(leg_in) or is_red(leg_in)):
      return None
    pattern = "RBR" if is_green(leg_in) else "DBR"
    proximal = max(float(base["Open"]), float(base["Close"]), float(base["High"]))
    distal = min(float(base["Low"]), float(leg_in["Low"]), float(leg_out["Low"]))
    if proximal <= distal:
      distal = float(base["Low"])
      proximal = float(base["High"])
    if proximal <= distal:
      return None

    future_df = df.iloc[idx + 2 :]
    if not future_df.empty:
      if float(future_df["Low"].min()) <= distal:
        return None
      if require_unmitigated and float(future_df["Low"].min()) <= proximal:
        return None

  elif zone_type == "Supply":
    if not is_red(leg_out):
      return None
    if not (is_red(leg_in) or is_green(leg_in)):
      return None
    pattern = "DBD" if is_red(leg_in) else "RBD"
    proximal = min(float(base["Open"]), float(base["Close"]), float(base["Low"]))
    distal = max(
        float(base["High"]), float(leg_in["High"]), float(leg_out["High"])
    )
    if distal <= proximal:
      proximal = float(base["Low"])
      distal = float(base["High"])
    if distal <= proximal:
      return None

    future_df = df.iloc[idx + 2 :]
    if not future_df.empty:
      if float(future_df["High"].max()) >= distal:
        return None
      if require_unmitigated and float(future_df["High"].max()) >= proximal:
        return None
  else:
    return None

  zone_width = proximal - distal
  if zone_width <= 0:
    return None

  cmp_price = float(df.iloc[-1]["Close"])
  if zone_type == "Demand":
    target = round(proximal + zone_width * 2.0, 2)
    dist_pct = round(((cmp_price - proximal) / max(cmp_price, 1e-9)) * 100, 2)
  else:
    target = round(proximal - zone_width * 2.0, 2)
    dist_pct = round(((proximal - cmp_price) / max(cmp_price, 1e-9)) * 100, 2)

  ts = df.index[idx]
  time_str = (
      ts.strftime("%Y-%m-%d %H:%M")
      if hasattr(ts, "strftime")
      else str(ts)
  )

  return {
      "Pattern": pattern,
      "Zone Type": zone_type,
      "Zone Time": time_str,
      "CMP": round(cmp_price, 2),
      "Proximal (Entry)": round(proximal, 2),
      "Distal (SL)": round(distal, 2),
      "Target (1:2)": target,
      "Dist %": dist_pct,
      "_zone_idx": idx,
      "_proximal": proximal,
      "_distal": distal,
      "_target": target,
  }


def scan_symbol(
    clean_df: pd.DataFrame,
    raw_symbol: str,
    interval_label: str,
    interval_code: str,
    lookback_candles: int,
    scan_demand: bool,
    scan_supply: bool,
    require_unmitigated: bool,
    min_leg_out_mult: float,
    max_base_range_ratio: float,
):
  if clean_df.empty or len(clean_df) < 5:
    return []

  n = len(clean_df)
  start_idx = max(1, n - int(lookback_candles) - 2)
  end_idx = n - 2

  rows = []
  for idx in range(start_idx, end_idx + 1):
    if scan_demand:
      z = validate_sd_zone(
          clean_df,
          idx,
          "Demand",
          require_unmitigated,
          min_leg_out_mult,
          max_base_range_ratio,
      )
      if z:
        z["Symbol"] = raw_symbol
        z["Interval"] = interval_label
        z["_iv_code"] = interval_code
        rows.append(z)

    if scan_supply:
      z = validate_sd_zone(
          clean_df,
          idx,
          "Supply",
          require_unmitigated,
          min_leg_out_mult,
          max_base_range_ratio,
      )
      if z:
        z["Symbol"] = raw_symbol
        z["Interval"] = interval_label
        z["_iv_code"] = interval_code
        rows.append(z)

  return rows
