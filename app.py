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
def build_pattern_chart(
    df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True
) -> go.Figure:
  pad_before = 12 if zoom_tight else 28
  pad_after = 12 if zoom_tight else 35
  win_start = max(0, int(zone["leg_in_idx"]) - pad_before)
  win_end = min(len(df), int(zone["leg_out_idx"]) + pad_after + 1)
  sub = df.iloc[win_start:win_end].copy()
  x_labels = [
      t.strftime("%d %b %H:%M") if hasattr(t, "strftime") else str(t)
      for t in sub.index
  ]

  fig = go.Figure(
      data=[
          go.Candlestick(
              x=x_labels,
              open=sub["Open"],
              high=sub["High"],
              low=sub["Low"],
              close=sub["Close"],
              increasing_line_color="#16a34a",
              increasing_fillcolor="#22c55e",
              decreasing_line_color="#dc2626",
              decreasing_fillcolor="#ef4444",
              name=sym,
          )
      ]
  )

  bs_pos = int(zone["base_start_idx"]) - win_start
  be_pos = int(zone["base_end_idx"]) - win_start
  last_pos = max(0, len(x_labels) - 1)

  y_top = max(float(zone["proximal"]), float(zone["distal"]))
  y_bot = min(float(zone["proximal"]), float(zone["distal"]))
  is_demand = zone["type"] == "Demand"
  line_col = "#22c55e" if is_demand else "#ef4444"

  fig.add_shape(
      type="rect",
      x0=max(0, bs_pos - 0.45),
      x1=last_pos,
      y0=y_bot,
      y1=y_top,
      fillcolor="rgba(250,204,21,0.22)",
      line=dict(color=line_col, width=2),
  )
  fig.add_hline(
      y=zone["proximal"],
      line_dash="dash",
      line_color="#f59e0b",
      line_width=1.6,
      annotation_text=f"ENTRY {zone['proximal']}",
      annotation_position="top right",
  )
  fig.add_hline(
      y=zone["distal"],
      line_dash="dot",
      line_color=line_col,
      line_width=1.6,
      annotation_text=f"SL {zone['distal']}",
      annotation_position="bottom right",
  )

  pat_slice = sub.iloc[max(0, bs_pos - 2) : min(len(sub), be_pos + 4)]
  if pat_slice.empty:
    pat_slice = sub
  y_min = min(float(pat_slice["Low"].min()), y_bot)
  y_max = max(float(pat_slice["High"].max()), y_top)
  margin = max((y_max - y_min) * 0.20, 0.5)

  fig.update_layout(
      title=dict(
          text=(
              f"{sym} [{tf}] {zone['pattern']} ({zone['type']}) [UNTESTED]"
              f" | E:{zone['proximal']} | SL:{zone['distal']} | D:{zone['dist_pct']}%"
          ),
          font=dict(size=12),
          y=0.97,
      ),
      xaxis_rangeslider_visible=False,
      yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=560,
      template="plotly_dark",
      margin=dict(l=15, r=15, t=95, b=20),
  )
  return fig


st.set_page_config(page_title="NSE Untested 4 S&D Scanner", layout="wide")
st.title("NSE Supply & Demand — Tested OFF (UNTESTED ONLY)")

IST = ZoneInfo("Asia/Kolkata")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')} | Tested Zones: BLOCKED")

preset = st.selectbox(
    "Index Preset",
    ["Nifty 50", "Nifty Next 50", "Both (Nifty 50 + Next 50)", "Custom"],
)
default_syms = (
    NIFTY_50
    if preset == "Nifty 50"
    else NIFTY_NEXT_50
    if preset == "Nifty Next 50"
    else list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50))
    if preset == "Both (Nifty 50 + Next 50)"
    else NIFTY_50[:10]
)
symbols_raw = st.text_area("Symbols (.NS)", "\n".join(default_syms), height=120)

tf_chk, tf_multi = st.columns([1.2, 2.8])
all_timeframes = tf_chk.checkbox("All Timeframes", value=False)
selected_tfs = tf_multi.multiselect(
    "Timeframes",
    ALL_TIMEFRAMES,
    default=["1D", "2h", "1h", "30m", "15m", "10m", "5m", "3m"],
    disabled=all_timeframes,
)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3, c4, c5 = st.columns(5)
period = c1.selectbox(
    "Period",
    ["5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "5000d", "max"],
    index=9,
)
lookback = c2.number_input("Lookback Candles (0=All)", min_value=0, max_value=20000, value=0, step=500)
top_n = c3.number_input("Top Zones / Stock / TF (0=All)", min_value=0, max_value=100, value=0, step=5)
min_dist_pct = c4.number_input("Min Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
max_dist_pct = c5.number_input("Max Distance % (0=All)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)

s_col, w_col = st.columns([2.5, 1.5])
sort_mode = s_col.selectbox(
    "Zone Priority / Sort",
    [
        "Closest to CMP (dist_pct asc)",
        "Deepest History (oldest untested first)",
        "Farthest from CMP (dist_pct desc)",
    ],
)
max_zone_width_pct = w_col.number_input("Max Zone Width % (0=All)", min_value=0.0, max_value=30.0, value=4.5, step=0.5)

rk_patterns = st.multiselect(
    "4 Patterns",
    ["DBR", "RBR", "RBD", "DBD"],
    default=["DBR", "RBR", "RBD", "DBD"],
)
impulse_min_atr = st.slider("Impulse Min ATR", 0.50, 2.50, 0.80, 0.05)

t_chk, t_box, t_custom = st.columns([1.1, 1.5, 1.4])
use_time_filter = t_chk.checkbox("Time Filter (IST)", value=False)
timing_slot = t_box.selectbox(
    "Timing (IST)",
    ["09:15-15:30", "09:15-10:30", "10:30-13:30", "13:30-15:30", "Last 60m", "Custom"],
    disabled=not use_time_filter,
)
custom_timing = t_custom.text_input("Custom HH:MM-HH:MM", value="09:15-15:15", disabled=not (use_time_filter and timing_slot == "Custom"))

if st.button("Scan & Show Pattern Chart", type="primary"):
  st.session_state.pop("sd_results", None)
  if not active_tfs:
    st.warning("कमीत कमी एक Timeframe निवडा.")
  else:
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols_raw.splitlines() if s.strip()))
    timing_cfg = _parse_timing_range(timing_slot, custom_timing, IST) if use_time_filter else None
    results, dfs = [], {}
    seen_keys = set()
    total_steps = max(1, len(symbols) * len(active_tfs))
    step = 0
    fetched_ok = fetched_empty = 0
    progress = st.progress(0)

    for sym in symbols:
      for tf in active_tfs:
        df = fetch_ohlc(sym, tf, period, CACHE_VER)
        if not df.empty:
          fetched_ok += 1
          dfs[(sym, tf)] = df
          zones = detect_4_sd_patterns(
              df,
              tf_label=tf,
              impulse_min_atr=float(impulse_min_atr),
              fresh_only=True,
              lookback_candles=int(lookback),
              timing_cfg=timing_cfg,
              max_zone_width_pct=float(max_zone_width_pct),
          )
          matched = [
              z for z in zones
              if z["rk_pattern"] in rk_patterns and z.get("fresh") == "UNTESTED"
          ]
          if float(min_dist_pct) > 0:
            matched = [z for z in matched if z["dist_pct"] >= float(min_dist_pct)]
          if float(max_dist_pct) > 0:
            matched = [z for z in matched if z["dist_pct"] <= float(max_dist_pct)]
          if int(top_n) > 0:
            matched = matched[: int(top_n)]
          last_idx = len(df) - 1
          last_ts = df.index[-1]
          for z in matched:
            k = (sym, tf, z["rk_pattern"], z["proximal"], z["distal"])
            if k in seen_keys:
              continue
            seen_keys.add(k)
            age_bars = max(0, last_idx - int(z["leg_out_idx"]))
            z_ts = df.index[int(z["leg_out_idx"])]
            hist_days = (last_ts - z_ts).days if hasattr(last_ts - z_ts, "days") else age_bars
            results.append({
                "Symbol": sym,
                "TF": tf,
                "age_bars": age_bars,
                "hist_days": max(0, int(hist_days)),
                **z,
            })
        else:
          fetched_empty += 1
        step += 1
        progress.progress(step / total_steps)

    results = [r for r in results if r.get("fresh") == "UNTESTED"]

    if sort_mode == "Deepest History (oldest untested first)":
      results.sort(key=lambda x: (-x["hist_days"], x["dist_pct"], -x["strength"]))
    elif sort_mode == "Farthest from CMP (dist_pct desc)":
      results.sort(key=lambda x: (-x["dist_pct"], -x["strength"]))
    else:
      results.sort(key=lambda x: (x["dist_pct"], -x["hist_days"], -x["strength"]))

    st.session_state["sd_results"] = results
    st.session_state["sd_dfs"] = dfs
    st.session_state["sd_stats"] = (fetched_ok, fetched_empty, len(results))

stats = st.session_state.get("sd_stats")
if stats:
  st.caption(f"Fetched OK: {stats[0]} | Empty/Failed: {stats[1]} | Untested Zones: {stats[2]}")

results = [r for r in st.session_state.get("sd_results", []) if r.get("fresh") == "UNTESTED"]
dfs = st.session_state.get("sd_dfs", {})

if results:
  z_col, t_col = st.columns([3, 1])
  labels = [
      f"{r['Symbol']} | {r['TF']} | {r['pattern']} ({r['type']}) | UNTESTED"
      f" | Days:{r.get('hist_days',0)} | {r['time']} | D:{r['dist_pct']}% | S:{r['strength']}"
      for r in results
  ]
  selected_idx = z_col.selectbox("झोन चार्ट निवडा", range(len(labels)), format_func=lambda i: labels[i])
  zoom_tight = t_col.checkbox("Tight Pattern Zoom", value=True)
  chosen = results[selected_idx]
  sym, tf = chosen["Symbol"], chosen["TF"]
  if (sym, tf) in dfs and not dfs[(sym, tf)].empty:
    st.plotly_chart(
        build_pattern_chart(dfs[(sym, tf)], sym, tf, chosen, zoom_tight=zoom_tight),
        use_container_width=True,
        config={"displayModeBar": False},
    )
  table_rows = [
      {k: v for k, v in r.items() if k not in ("leg_in_idx", "base_start_idx", "base_end_idx", "leg_out_idx")}
      for r in results
  ]
  st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
else:
  st.info("स्कॅन केल्यानंतर येथे फक्त 100% Untested झोनच दिसतील.")
