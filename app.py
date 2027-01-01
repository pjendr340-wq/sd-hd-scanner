from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

NIFTY_50 = [
    "RELIANCE.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS", "KOTAKBANK.NS",
    "HINDUNILVR.NS", "INFY.NS", "AXISBANK.NS", "TITAN.NS", "ADANIPORTS.NS",
    "M&M.NS", "MARUTI.NS", "ETERNAL.NS", "HCLTECH.NS", "ITC.NS",
    "BSE.NS", "NTPC.NS", "ULTRACEMCO.NS", "BEL.NS", "TATASTEEL.NS",
    "HINDALCO.NS", "SHRIRAMFIN.NS", "JSWSTEEL.NS", "INDIGO.NS", "POWERGRID.NS",
    "GRASIM.NS", "BAJAJ-AUTO.NS", "TECHM.NS", "ASIANPAINT.NS", "EICHERMOT.NS",
    "TRENT.NS", "BAJAJFINSV.NS", "NESTLEIND.NS", "COALINDIA.NS", "APOLLOHOSP.NS",
    "ADANIENT.NS", "ONGC.NS", "SBILIFE.NS", "DRREDDY.NS", "CIPLA.NS",
    "MAXHEALTH.NS", "JIOFIN.NS", "TATACONSUM.NS", "HDFCLIFE.NS", "TMPV.NS",
]

NIFTY_NEXT_50 = [
    "ABB.NS", "ADANIENSOL.NS", "ADANIGREEN.NS", "AMBUJACEM.NS", "APOLLOHOSP.NS",
    "BAJAJHLDNG.NS", "BANKBARODA.NS", "BOSCHLTD.NS", "CANBK.NS", "CGPOWER.NS",
    "CHOLAFIN.NS", "DABUR.NS", "DLF.NS", "DMART.NS", "GAIL.NS",
    "GODREJCP.NS", "HAL.NS", "HAVELLS.NS", "HYUNDAI.NS", "ICICIPRULI.NS",
    "INDHOTEL.NS", "IOC.NS", "IRCTC.NS", "JINDALSTEL.NS", "LICI.NS",
    "LODHA.NS", "LTIM.NS", "MAZDOCK.NS", "NAUKRI.NS", "NHPC.NS",
    "NMDC.NS", "PFC.NS", "PIDILITIND.NS", "PNB.NS", "RECLTD.NS",
    "SBICARD.NS", "SHREECEM.NS", "SIEMENS.NS", "SOLARINDS.NS", "SUZLON.NS",
    "TATAPOWER.NS", "TORNTPHARM.NS", "TVSMOTOR.NS", "UNITDSPR.NS", "VBL.NS",
    "VEDL.NS", "ZYDUSLIFE.NS",
]

ALL_TIMEFRAMES = ["3m", "5m", "10m", "15m", "30m", "1h", "75m", "2h", "125m"]

TIMEFRAME_MAP = {
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "75m": ("15m", "75min"),
    "2h": ("60m", "2h"),
    "125m": ("5m", "125min"),
}


def _parse_timing_range(slot: str, custom_range: str, ist: ZoneInfo):
  if slot == "Last 60m":
    now_ist = datetime.now(ist)
    return ("dt", now_ist - timedelta(minutes=60), now_ist)
  raw = custom_range.strip() if slot == "Custom" else slot
  try:
    s_txt, e_txt = [p.strip() for p in raw.split("-", 1)]
    sh, sm = [int(x) for x in s_txt.split(":")]
    eh, em = [int(x) for x in e_txt.split(":")]
    return ("time", time(sh, sm), time(eh, em))
  except Exception:
    return ("time", time(9, 15), time(15, 30))


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlc(symbol: str, tf_label: str, period: str) -> pd.DataFrame:
  ist = ZoneInfo("Asia/Kolkata")
  yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
  effective_period = period
  if yf_interval == "1m" and period not in ("1d", "5d"):
    effective_period = "5d"
  elif yf_interval in ("5m", "15m", "30m") and period in ("1y", "2y", "max"):
    effective_period = "60d"
  try:
    df = yf.download(
        symbol,
        period=effective_period,
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
    )
  except Exception:
    return pd.DataFrame()
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(ist)
  if resample_rule:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
      agg["Volume"] = "sum"
    df = (
        df.resample(resample_rule, origin="start_day")
        .agg(agg)
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
  return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  tr = pd.concat(
      [
          df["High"] - df["Low"],
          (df["High"] - df["Close"].shift(1)).abs(),
          (df["Low"] - df["Close"].shift(1)).abs(),
      ],
      axis=1,
  ).max(axis=1)
  return tr.rolling(period).mean()


def _is_boring(row, max_body_ratio: float = 0.50) -> bool:
  rng = float(row["High"] - row["Low"])
  return rng > 0 and (abs(float(row["Close"] - row["Open"])) / rng) <= max_body_ratio


def _is_impulse(row, min_body_ratio: float, bullish: bool) -> bool:
  rng = float(row["High"] - row["Low"])
  if rng <= 0:
    return False
  body = abs(float(row["Close"] - row["Open"]))
  ok = (
      (float(row["Close"]) > float(row["Open"]))
      if bullish
      else (float(row["Close"]) < float(row["Open"]))
  )
  return ok and ((body / rng) >= min_body_ratio)


def _is_zone_fresh(
    df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  return (
      not bool((future["High"] >= proximal).any())
      if zone_type == "Supply"
      else not bool((future["Low"] <= proximal).any())
  )


def _match_timing(ts, timing_cfg) -> bool:
  if timing_cfg is None:
    return True
  mode, start_v, end_v = timing_cfg
  if mode == "dt":
    return True if ts.tzinfo is None else (start_v <= ts <= end_v)
  if not hasattr(ts, "time"):
    return True
  cur_t = ts.time()
  return (
      (start_v <= cur_t <= end_v)
      if start_v <= end_v
      else ((cur_t >= start_v) or (cur_t <= end_v))
  )


def detect_ravi_kumar_zones(
    df: pd.DataFrame,
    base_max_candles: int = 3,
    boring_body_ratio: float = 0.50,
    impulse_body_ratio: float = 0.60,
    legin_to_base_mult: float = 1.6,
    legin_atr_mult: float = 1.1,
    legout_to_base_mult: float = 2.2,
    min_leg_atr_mult: float = 1.2,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
) -> list[dict]:
  zones = []
  if df is None or len(df) < 25:
    return zones
  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)
  start_i = 16 if lookback_candles <= 0 else max(16, len(df) - lookback_candles)
  for leg_out_idx in range(start_i, len(df) - 1):
    ts = df.index[leg_out_idx]
    if not _match_timing(ts, timing_cfg):
      continue
    leg_out = df.iloc[leg_out_idx]
    lo_rng = float(leg_out["High"] - leg_out["Low"])
    cur_atr = (
        float(atr.iloc[leg_out_idx])
        if pd.notna(atr.iloc[leg_out_idx])
        else 0.0
    )
    if lo_rng <= 0 or cur_atr <= 0:
      continue
    for base_len in range(1, base_max_candles + 1):
      base_start = leg_out_idx - base_len
      base_end = leg_out_idx - 1
      leg_in_idx = base_start - 1
      if leg_in_idx < 1:
        continue
      base_df = df.iloc[base_start : base_end + 1]
      if not all(_is_boring(r, boring_body_ratio) for _, r in base_df.iterrows()):
        continue
      base_h, base_l = float(base_df["High"].max()), float(base_df["Low"].min())
      base_rng = base_h - base_l
      if (
          base_rng <= 0
          or lo_rng < (legout_to_base_mult * base_rng)
          or lo_rng < (min_leg_atr_mult * cur_atr)
      ):
        continue
      leg_in = df.iloc[leg_in_idx]
      li_rng = float(leg_in["High"] - leg_in["Low"])
      if li_rng < (legin_atr_mult * cur_atr) or li_rng < (
          legin_to_base_mult * base_rng
      ):
        continue
      if lo_rng < li_rng:
        continue
      li_bull = _is_impulse(leg_in, impulse_body_ratio, True)
      li_bear = _is_impulse(leg_in, impulse_body_ratio, False)
      lo_bull = _is_impulse(leg_out, impulse_body_ratio, True)
      lo_bear = _is_impulse(leg_out, impulse_body_ratio, False)
      pattern = zone_type = proximal = distal = None
      if li_bull and lo_bear and float(leg_out["Close"]) < base_l:
        pattern, zone_type = "RBD", "Supply"
        proximal = max(
            float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
        )
        distal = max(base_h, float(leg_in["High"]))
      elif li_bear and lo_bull and float(leg_out["Close"]) > base_h:
        pattern, zone_type = "DBR", "Demand"
        proximal = min(
            float(base_df.iloc[-1]["Open"]), float(base_df.iloc[-1]["Close"])
        )
        distal = min(base_l, float(leg_in["Low"]))
      elif li_bear and lo_bear and float(leg_out["Close"]) < base_l:
        pattern, zone_type = "DBD", "Supply"
        proximal, distal = base_h, max(base_h, float(leg_in["High"]))
      elif li_bull and lo_bull and float(leg_out["Close"]) > base_h:
        pattern, zone_type = "RBR", "Demand"
        proximal, distal = base_l, min(base_l, float(leg_in["Low"]))
      if pattern is None or abs(distal - proximal) <= 0:
        continue
      is_fresh = _is_zone_fresh(df, leg_out_idx, zone_type, proximal)
      if fresh_only and not is_fresh:
        continue
      ts_str = (
          ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
      )
      strength = round(
          (li_rng / cur_atr)
          + (lo_rng / cur_atr)
          + (li_rng / base_rng)
          + (lo_rng / base_rng),
          2,
      )
      dist_pct = (
          round(abs(cur_price - float(proximal)) / cur_price * 100, 2)
          if cur_price > 0
          else 0.0
      )
      zones.append({
          "time": ts_str,
          "leg_in_idx": leg_in_idx,
          "base_start_idx": base_start,
          "base_end_idx": base_end,
          "leg_out_idx": leg_out_idx,
          "type": zone_type,
          "pattern": pattern,
          "base": base_len,
          "proximal": round(float(proximal), 2),
          "distal": round(float(distal), 2),
          "dist_pct": dist_pct,
          "li_atr": round(float(li_rng / cur_atr), 2),
          "lo_atr": round(float(lo_rng / cur_atr), 2),
          "strength": strength,
          "fresh": "Yes" if is_fresh else "Tested",
      })
  zones.sort(key=lambda x: (x["dist_pct"], -x["strength"]))
  return zones
