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

ALL_TIMEFRAMES = [
    "1m", "3m", "5m", "10m", "15m", "30m", "1h", "75m", "2h", "125m", "1D"
]

TIMEFRAME_MAP = {
    "1m": ("1m", None),
    "3m": ("1m", "3min"),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "1h": ("60m", None),
    "75m": ("15m", "75min"),
    "2h": ("60m", "2h"),
    "125m": ("5m", "125min"),
    "1D": ("1d", None),
}

MAX_HISTORY_DAYS = 5000
CACHE_VER = "untested_v3"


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
def fetch_ohlc(symbol: str, tf_label: str, period: str, cache_ver: str = CACHE_VER) -> pd.DataFrame:
  _ = cache_ver
  ist = ZoneInfo("Asia/Kolkata")
  yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
  effective_period = period
  if yf_interval == "1m" and period not in ("1d", "5d"):
    effective_period = "5d"
  elif yf_interval in ("5m", "15m", "30m") and period in (
      "1y", "2y", "5y", "10y", "5000d", "max"
  ):
    effective_period = "60d"
  elif yf_interval == "60m" and period in ("5y", "10y", "5000d", "max"):
    effective_period = "730d"
  elif yf_interval == "1d" and period in ("5d", "1mo", "5000d"):
    effective_period = "max"

  df = pd.DataFrame()
  try:
    df = yf.download(
        symbol,
        period=effective_period,
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if (df is None or df.empty or len(df) < 120) and yf_interval == "1d":
      tkr_df = yf.Ticker(symbol).history(period="max", interval="1d", auto_adjust=False)
      if tkr_df is not None and not tkr_df.empty and len(tkr_df) > len(df if df is not None else []):
        df = tkr_df
  except Exception:
    return pd.DataFrame()

  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  needed = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
  if len(needed) < 4:
    return pd.DataFrame()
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


def _is_zone_fresh(
    df: pd.DataFrame,
    start_idx: int,
    zone_type: str,
    proximal: float,
    distal: float,
    cur_price: float,
) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  tol = max(abs(proximal) * 1e-4, 1e-6)
  if zone_type == "Supply":
    touched = bool((future["High"] >= (proximal - tol)).any())
    breached = cur_price >= (distal - tol)
    return (not touched) and (not breached)
  touched = bool((future["Low"] <= (proximal + tol)).any())
  breached = cur_price <= (distal + tol)
  return (not touched) and (not breached)


def _match_timing(ts, timing_cfg, tf_label: str) -> bool:
  if timing_cfg is None or tf_label == "1D":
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


def _is_strong_impulse(
    row, atr_val: float, direction: str, min_atr_mult: float = 0.80
) -> bool:
  o, h, l, c = (
      float(row["Open"]),
      float(row["High"]),
      float(row["Low"]),
      float(row["Close"]),
  )
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng < min_atr_mult * atr_val or body < 0.55 * rng:
    return False
  return (c > o) if direction == "up" else (c < o)


def _is_small_boring(row, atr_val: float, leg_in_rng: float) -> bool:
  o, h, l, c = (
      float(row["Open"]),
      float(row["High"]),
      float(row["Low"]),
      float(row["Close"]),
  )
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng <= 0:
    return False
  if rng > 0.65 * atr_val:
    return False
  if body > 0.55 * rng:
    return False
  if leg_in_rng > 0 and rng > 0.65 * leg_in_rng:
    return False
  return True


def detect_4_sd_patterns(
    df: pd.DataFrame,
    tf_label: str = "15m",
    impulse_min_atr: float = 0.80,
    fresh_only: bool = True,
    lookback_candles: int = 0,
    timing_cfg=None,
    max_zone_width_pct: float = 4.5,
) -> list[dict]:
  _ = fresh_only
  zones = []
  if df is None or len(df) < 20:
    return zones

  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)
  start_i = 15 if lookback_candles <= 0 else max(15, len(df) - int(lookback_candles))

  # c1 = Strong Impulse In, c2 = Small Boring Base, c3 = Strong Impulse Out
  for i in range(start_i, len(df) - 1):
    ts3 = df.index[i]
    if not _match_timing(ts3, timing_cfg, tf_label):
      continue

    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if cur_atr <= 0:
      continue

    c1 = df.iloc[i - 2]
    c2 = df.iloc[i - 1]
    c3 = df.iloc[i]

    c1_rng = float(c1["High"] - c1["Low"])
    c3_rng = float(c3["High"] - c3["Low"])

    if not _is_small_boring(c2, cur_atr, c1_rng):
      continue

    c2_o, c2_c = float(c2["Open"]), float(c2["Close"])
    c2_h, c2_l = float(c2["High"]), float(c2["Low"])
    c2_top, c2_bot = max(c2_o, c2_c), min(c2_o, c2_c)
    ts_str = ts3.strftime("%Y-%m-%d %H:%M") if hasattr(ts3, "strftime") else str(ts3)

    li_atr = round(c1_rng / cur_atr, 2)
    lo_atr = round(c3_rng / cur_atr, 2)
    strength = round(li_atr + lo_atr, 2)

    # Demand: DBR (Red -> Boring -> Green) | RBR (Green -> Boring -> Green)
    if _is_strong_impulse(c3, cur_atr, "up", max(impulse_min_atr, 0.85)):
      if _is_strong_impulse(c1, cur_atr, "down", impulse_min_atr):
        rk_pat = "DBR"
      elif _is_strong_impulse(c1, cur_atr, "up", impulse_min_atr):
        rk_pat = "RBR"
      else:
        continue

      proximal = c2_top
      distal = c2_l
      if proximal <= distal:
        continue
      width_pct = (proximal - distal) / proximal * 100
      if width_pct < 0.10 or (max_zone_width_pct > 0 and width_pct > max_zone_width_pct):
        continue
      if not _is_zone_fresh(df, i, "Demand", proximal, distal, cur_price):
        continue

      dist_pct = round(abs(cur_price - proximal) / cur_price * 100, 2) if cur_price > 0 else 0.0
      zones.append({
          "time": ts_str,
          "leg_in_idx": i - 2,
          "base_start_idx": i - 1,
          "base_end_idx": i - 1,
          "leg_out_idx": i,
          "type": "Demand",
          "rk_pattern": rk_pat,
          "pattern": f"{rk_pat} (IMP-BOR-IMP)",
          "proximal": round(proximal, 2),
          "distal": round(distal, 2),
          "dist_pct": dist_pct,
          "li_atr": li_atr,
          "lo_atr": lo_atr,
          "strength": strength,
          "fresh": "UNTESTED",
      })

    # Supply: RBD (Green -> Boring -> Red) | DBD (Red -> Boring -> Red)
    if _is_strong_impulse(c3, cur_atr, "down", max(impulse_min_atr, 0.85)):
      if _is_strong_impulse(c1, cur_atr, "up", impulse_min_atr):
        rk_pat = "RBD"
      elif _is_strong_impulse(c1, cur_atr, "down", impulse_min_atr):
        rk_pat = "DBD"
      else:
        continue

      proximal = c2_bot
      distal = c2_h
      if distal <= proximal:
        continue
      width_pct = (distal - proximal) / distal * 100
      if width_pct < 0.10 or (max_zone_width_pct > 0 and width_pct > max_zone_width_pct):
        continue
      if not _is_zone_fresh(df, i, "Supply", proximal, distal, cur_price):
        continue

      dist_pct = round(abs(cur_price - proximal) / cur_price * 100, 2) if cur_price > 0 else 0.0
      zones.append({
          "time": ts_str,
          "leg_in_idx": i - 2,
          "base_start_idx": i - 1,
          "base_end_idx": i - 1,
          "leg_out_idx": i,
          "type": "Supply",
          "rk_pattern": rk_pat,
          "pattern": f"{rk_pat} (IMP-BOR-IMP)",
          "proximal": round(proximal, 2),
          "distal": round(distal, 2),
          "dist_pct": dist_pct,
          "li_atr": li_atr,
          "lo_atr": lo_atr,
          "strength": strength,
          "fresh": "UNTESTED",
      })

  deduped = []
  for z in sorted(zones, key=lambda x: (-x["strength"], x["dist_pct"])):
    p = z["proximal"]
    if any(
        k["type"] == z["type"]
        and k["rk_pattern"] == z["rk_pattern"]
        and k["proximal"] > 0
        and abs(p - k["proximal"]) / k["proximal"] <= 0.0035
        for k in deduped
    ):
      continue
    deduped.append(z)
  return deduped
