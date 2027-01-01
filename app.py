from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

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
    "1m": ("1m", None), "3m": ("1m", "3min"), "5m": ("5m", None),
    "10m": ("5m", "10min"), "15m": ("15m", None), "30m": ("30m", None),
    "1h": ("60m", None), "75m": ("15m", "75min"), "2h": ("60m", "2h"),
    "125m": ("5m", "125min"), "1D": ("1d", None),
}

CACHE_VER = "ravi_4pat_sym_v1"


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
  yf_interval, resample_rule = TIMEFRAME_MAP[tf_label]
  effective_period = period
  if yf_interval == "1m" and period not in ("1d", "5d"):
    effective_period = "5d"
  elif yf_interval in ("5m", "15m", "30m") and period in ("1y", "2y", "5y", "10y", "5000d", "max"):
    effective_period = "60d"
  elif yf_interval == "60m" and period in ("5y", "10y", "5000d", "max"):
    effective_period = "730d"
  elif yf_interval == "1d" and period in ("5d", "1mo", "5000d"):
    effective_period = "max"

  df = pd.DataFrame()
  try:
    df = yf.download(symbol, period=effective_period, interval=yf_interval, progress=False, auto_adjust=False, threads=False)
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
  if len([c for c in ["Open", "High", "Low", "Close"] if c in df.columns]) < 4:
    return pd.DataFrame()
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if resample_rule:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
      agg["Volume"] = "sum"
    df = df.resample(resample_rule, origin="start_day").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
  return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
  tr = pd.concat([
      df["High"] - df["Low"],
      (df["High"] - df["Close"].shift(1)).abs(),
      (df["Low"] - df["Close"].shift(1)).abs(),
  ], axis=1).max(axis=1)
  return tr.rolling(period).mean()


def _is_zone_fresh(df: pd.DataFrame, start_idx: int, zone_type: str, proximal: float, distal: float, cur_price: float) -> bool:
  future = df.iloc[start_idx + 1 :]
  if future.empty:
    return True
  tol = max(abs(proximal) * 1e-4, 1e-6)
  if zone_type == "Supply":
    return (not bool((future["High"] >= (proximal - tol)).any())) and (cur_price < (distal - tol))
  return (not bool((future["Low"] <= (proximal + tol)).any())) and (cur_price > (distal + tol))


def _match_timing(ts, timing_cfg, tf_label: str) -> bool:
  if timing_cfg is None or tf_label == "1D":
    return True
  mode, start_v, end_v = timing_cfg
  if mode == "dt":
    return True if ts.tzinfo is None else (start_v <= ts <= end_v)
  if not hasattr(ts, "time"):
    return True
  cur_t = ts.time()
  return (start_v <= cur_t <= end_v) if start_v <= end_v else ((cur_t >= start_v) or (cur_t <= end_v))


def _is_body_gt_wick_impulse(row, atr_val: float, direction: str, min_atr_mult: float = 0.65) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  wick = rng - body
  if atr_val <= 0 or rng <= 0 or body <= wick or rng < min_atr_mult * atr_val:
    return False
  return (c > o) if direction == "up" else (c < o)


def detect_4_sd_patterns(
    df: pd.DataFrame, tf_label: str = "15m", impulse_min_atr: float = 0.65,
    leg_out_min_atr: float = 1.15, fresh_only: bool = True, lookback_candles: int = 0,
    timing_cfg=None, max_zone_width_pct: float = 8.0, strict_boring: bool = False,
    debug_stats: dict | None = None,
) -> list[dict]:
  _ = fresh_only
  zones = []
  dbg = {"c2_fail": 0, "c3_vs_c1_fail": 0, "pat_fail": 0, "width_fail": 0, "fresh_fail": 0}
  if df is None or len(df) < 20:
    if debug_stats is not None:
      debug_stats.update(dbg)
    return zones

  cur_price = float(df["Close"].iloc[-1])
  atr = compute_atr(df, 14)
  start_i = 15 if lookback_candles <= 0 else max(15, len(df) - int(lookback_candles))
  leg_out_atr = max(impulse_min_atr, leg_out_min_atr)
  bor_atr_cap = 0.45 if strict_boring else 0.75
  bor_body_cap = 0.40 if strict_boring else 0.65
  bor_c1_cap = 0.45 if strict_boring else 0.80

  for i in range(start_i, len(df) - 1):
    ts3 = df.index[i]
    if not _match_timing(ts3, timing_cfg, tf_label):
      continue
    cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if cur_atr <= 0:
      continue
    c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
    c1_rng, c3_rng = float(c1["High"] - c1["Low"]), float(c3["High"] - c3["Low"])
    c1_body, c3_body = abs(float(c1["Close"]) - float(c1["Open"])), abs(float(c3["Close"]) - float(c3["Open"]))

    c2_rng, c2_body = float(c2["High"] - c2["Low"]), abs(float(c2["Close"]) - float(c2["Open"]))
    if c2_rng <= 0 or c2_rng > bor_atr_cap * cur_atr or c2_body > bor_body_cap * c2_rng or (c1_rng > 0 and c2_rng > bor_c1_cap * c1_rng):
      dbg["c2_fail"] += 1
      continue
    if c3_rng < c1_rng or c3_body < c1_body:
      dbg["c3_vs_c1_fail"] += 1
      continue

    c2_top, c2_bot = max(float(c2["Open"]), float(c2["Close"])), min(float(c2["Open"]), float(c2["Close"]))
    dem_dist = min(float(c1["Low"]), float(c2["Low"]), float(c3["Low"]))
    sup_dist = max(float(c1["High"]), float(c2["High"]), float(c3["High"]))
    ts_str = ts3.strftime("%Y-%m-%d %H:%M") if hasattr(ts3, "strftime") else str(ts3)
    li_atr, lo_atr = round(c1_rng / cur_atr, 2), round(c3_rng / cur_atr, 2)
    strength = round(li_atr + lo_atr, 2)
    added = False

    # 4 सममितीय पॅटर्न: DBR/RBR (Demand) आणि DBD/RBD (Supply)
    rules = [
        ("Demand", "up", "down", "DBR", c2_top, dem_dist),
        ("Demand", "up", "up", "RBR", c2_top, dem_dist),
        ("Supply", "down", "down", "DBD", c2_bot, sup_dist),
        ("Supply", "down", "up", "RBD", c2_bot, sup_dist),
    ]
    for ztype, d_out, d_in, rk_pat, prox, dist in rules:
      if not _is_body_gt_wick_impulse(c3, cur_atr, d_out, leg_out_atr):
        continue
      if not _is_body_gt_wick_impulse(c1, cur_atr, d_in, impulse_min_atr):
        continue
      if (ztype == "Demand" and prox <= dist) or (ztype == "Supply" and dist <= prox):
        continue
      w = (prox - dist) / prox * 100 if ztype == "Demand" else (dist - prox) / dist * 100
      w_cap = max_zone_width_pct if max_zone_width_pct > 0 else 999
      if not (0.05 <= w <= w_cap):
        dbg["width_fail"] += 1
        continue
      if not _is_zone_fresh(df, i, ztype, prox, dist, cur_price):
        dbg["fresh_fail"] += 1
        continue
      mid = round((prox + dist) / 2, 2)
      dist_pct = round(abs(cur_price - mid) / cur_price * 100, 2) if cur_price > 0 else 0.0
      zones.append({
          "time": ts_str, "leg_in_idx": i - 2, "base_start_idx": i - 1, "base_end_idx": i - 1, "leg_out_idx": i,
          "type": ztype, "rk_pattern": rk_pat, "pattern": f"{rk_pat} (UOC Body>Wick)",
          "proximal": round(prox, 2), "distal": round(dist, 2), "midpoint": mid,
          "dist_pct": dist_pct, "li_atr": li_atr, "lo_atr": lo_atr, "strength": strength, "fresh": "UNTESTED",
      })
      added = True
      break
    if not added:
      dbg["pat_fail"] += 1

  if debug_stats is not None:
    debug_stats.update(dbg)
  deduped = []
  for z in sorted(zones, key=lambda x: (-x["strength"], x["dist_pct"])):
    p = z["proximal"]
    if any(k["type"] == z["type"] and k["rk_pattern"] == z["rk_pattern"] and k["proximal"] > 0 and abs(p - k["proximal"]) / k["proximal"] <= 0.0035 for k in deduped):
      continue
    deduped.append(z)
  return deduped


def build_pattern_chart(df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True) -> go.Figure:
  pad_before, pad_after = (12, 12) if zoom_tight else (28, 35)
  win_start = max(0, int(zone["leg_in_idx"]) - pad_before)
  win_end = min(len(df), int(zone["leg_out_idx"]) + pad_after + 1)
  sub = df.iloc[win_start:win_end].copy()
  if sub.empty:
    sub = df.tail(30).copy()
  x_labels = [t.strftime("%d %b %H:%M") if hasattr(t, "strftime") else str(t) for t in sub.index]
  fig = go.Figure(data=[go.Candlestick(
      x=x_labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
      increasing_line_color="#16a34a", increasing_fillcolor="#22c55e",
      decreasing_line_color="#dc2626", decreasing_fillcolor="#ef4444", name=sym,
  )])
  bs_pos = int(zone["base_start_idx"]) - win_start
  be_end = int(zone["base_end_idx"]) - win_start + 4
  last_pos = max(0, len(x_labels) - 1)
  y_top, y_bot = max(float(zone["proximal"]), float(zone["distal"])), min(float(zone["proximal"]), float(zone["distal"]))
  line_col = "#22c55e" if zone["type"] == "Demand" else "#ef4444"
  fig.add_shape(type="rect", x0=max(0, bs_pos - 0.45), x1=last_pos, y0=y_bot, y1=y_top, fillcolor="rgba(250,204,21,0.22)", line=dict(color=line_col, width=2))
  fig.add_hline(y=zone["proximal"], line_dash="dash", line_color="#f59e0b", line_width=1.6, annotation_text=f"ENTRY {zone['proximal']}", annotation_position="top right")
  fig.add_hline(y=zone["distal"], line_dash="dot", line_color=line_col, line_width=1.6, annotation_text=f"SL {zone['distal']}", annotation_position="bottom right")
  s_idx = max(0, min(bs_pos - 2, len(sub)))
  e_idx = max(s_idx, min(len(sub), be_end))
  pat_slice = sub.iloc[s_idx:e_idx]
  if pat_slice.empty:
    pat_slice = sub
  y_min, y_max = min(float(pat_slice["Low"].min()), y_bot), max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.20, 0.5)
  fig.update_layout(
      title=dict(text=f"{sym} [{tf}] {zone['pattern']} ({zone['type']}) [UNTESTED] | E:{zone['proximal']} | SL:{zone['distal']} | D:{zone['dist_pct']}%", font=dict(size=12), y=0.97),
      xaxis_rangeslider_visible=False, yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=560, template="plotly_dark", margin=dict(l=15, r=15, t=95, b=20),
  )
  return fig


def select_balanced_deep_and_close(results: list[dict], per_pair_each: int = 3) -> list[dict]:
  buckets = {}
  for r in results:
    buckets.setdefault((r["Symbol"], r["TF"]), []).append(r)
  picked, seen = [], set()
  for _, grp in buckets.items():
    oldest = sorted(grp, key=lambda x: (-x.get("hist_days", 0), x["leg_out_idx"], -x["strength"]))[:per_pair_each]
    closest = sorted(grp, key=lambda x: (x["dist_pct"], -x.get("hist_days", 0), -x["strength"]))[:per_pair_each]
    for item in oldest + closest:
      key = (item["Symbol"], item["TF"], item["rk_pattern"], item["proximal"], item["distal"])
      if key not in seen:
        seen.add(key)
        item_copy = dict(item)
        in_old = item in oldest
        in_cls = item in closest
        item_copy["bucket"] = "BOTH" if (in_old and in_cls) else ("DEEP" if in_old else "CLOSE")
        picked.append(item_copy)
  picked.sort(key=lambda x: (0 if x.get("bucket") in ("DEEP", "BOTH") else 1, -x.get("hist_days", 0) if x.get("bucket") in ("DEEP", "BOTH") else x["dist_pct"]))
  return picked
