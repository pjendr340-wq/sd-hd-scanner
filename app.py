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
def build_zone_chart(df: pd.DataFrame, row_info: dict) -> go.Figure:
  z_idx = int(row_info["_zone_idx"])
  left = max(0, z_idx - 25)
  right = min(len(df), z_idx + 35)
  sub = df.iloc[left:right].copy()

  x_labels = [
      ts.strftime("%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
      for ts in sub.index
  ]
  rel_zone_pos = z_idx - left

  fig = go.Figure()
  fig.add_trace(
      go.Candlestick(
          x=x_labels,
          open=sub["Open"],
          high=sub["High"],
          low=sub["Low"],
          close=sub["Close"],
          name=row_info["Symbol"],
      )
  )

  prox = float(row_info["_proximal"])
  dist = float(row_info["_distal"])
  tgt = float(row_info["_target"])
  is_dem = row_info["Zone Type"] == "Demand"

  zone_color = (
      "rgba(0, 200, 120, 0.22)" if is_dem else "rgba(235, 64, 52, 0.22)"
  )
  border_color = "#00b06b" if is_dem else "#e03e2f"

  x_start = x_labels[max(0, rel_zone_pos - 1)]
  x_end = x_labels[-1]

  fig.add_shape(
      type="rect",
      x0=x_start,
      x1=x_end,
      y0=min(prox, dist),
      y1=max(prox, dist),
      fillcolor=zone_color,
      line=dict(color=border_color, width=1.5),
  )

  fig.add_hline(
      y=prox,
      line_dash="dot",
      line_color=border_color,
      annotation_text=f"Proximal: {prox:.2f}",
      annotation_position="top left",
  )
  fig.add_hline(
      y=dist,
      line_dash="dash",
      line_color="#ff4b4b",
      annotation_text=f"Distal: {dist:.2f}",
      annotation_position="bottom left",
  )
  fig.add_hline(
      y=tgt,
      line_dash="solid",
      line_color="#1f77b4",
      annotation_text=f"Target: {tgt:.2f}",
      annotation_position="top right",
  )

  fig.update_layout(
      title=(
          f"{row_info['Symbol']} ({row_info['Interval']}) - {row_info['Pattern']}"
          f" {row_info['Zone Type']}"
      ),
      xaxis_title="Candle Time",
      yaxis_title="Price",
      xaxis_rangeslider_visible=False,
      height=460,
      margin=dict(l=10, r=10, t=45, b=10),
  )
  return fig


with st.sidebar:
  st.header("Scanner Settings")
  group_name = st.selectbox("Stock Group", list(DEFAULT_GROUPS.keys()))
  custom_symbols_text = st.text_area(
      "Symbols (comma or newline separated)",
      value=", ".join(DEFAULT_GROUPS[group_name]),
      height=110,
  )
  selected_intervals = st.multiselect(
      "Timeframes",
      list(INTERVAL_MAP.keys()),
      default=["60 Minutes (1h)"],
  )
  scan_demand = st.checkbox("Scan Demand Zones", value=True)
  scan_supply = st.checkbox("Scan Supply Zones", value=True)
  require_unmitigated = st.checkbox(
      "Fresh / Unmitigated Zones Only", value=True
  )
  include_chart = st.checkbox("Include Zone Chart", value=True)
  lookback_candles = st.number_input(
      "Lookback Candles", min_value=50, max_value=3000, value=400, step=50
  )
  max_base_range_ratio = st.slider(
      "Max Base Range vs Impulse",
      min_value=0.20,
      max_value=0.90,
      value=0.65,
      step=0.05,
  )
  min_leg_out_mult = st.slider(
      "Min Leg-Out Multiplier vs Leg-In",
      min_value=0.80,
      max_value=3.00,
      value=1.10,
      step=0.05,
  )
  run_scan = st.button("Scan Now", type="primary", use_container_width=True)
raw_symbols = [
    s.strip()
    for s in custom_symbols_text.replace("\n", ",").split(",")
    if s.strip()
]

if run_scan:
  if not raw_symbols:
    st.warning("कृपया किमान एक स्टॉक सिंबल टाका.")
  elif not selected_intervals:
    st.warning("कृपया किमान एक टाइमफ्रेम निवडा.")
  elif not (scan_demand or scan_supply):
    st.warning("Demand किंवा Supply पैकी किमान एक पर्याय निवडा.")
  else:
    all_rows = []
    total_tasks = len(raw_symbols) * len(selected_intervals)
    step = 0
    pbar = st.progress(0.0, text="Scanning...")
    max_days_used = 30

    for iv_label in selected_intervals:
      iv_code, iv_days = INTERVAL_MAP[iv_label]
      if iv_days > max_days_used:
        max_days_used = iv_days

      for raw_sym in raw_symbols:
        yf_sym = to_yf_ticker(raw_sym)
        raw_df = fetch_interval_data(yf_sym, iv_code, iv_days)
        clean_df = prepare_df(raw_df)
        found = scan_symbol(
            clean_df=clean_df,
            raw_symbol=raw_sym,
            interval_label=iv_label,
            interval_code=iv_code,
            lookback_candles=int(lookback_candles),
            scan_demand=scan_demand,
            scan_supply=scan_supply,
            require_unmitigated=require_unmitigated,
            min_leg_out_mult=float(min_leg_out_mult),
            max_base_range_ratio=float(max_base_range_ratio),
        )
        all_rows.extend(found)
        step += 1
        pbar.progress(
            min(step / max(total_tasks, 1), 1.0),
            text=f"Scanning {raw_sym} ({iv_label})...",
        )

    pbar.empty()
    st.session_state["scan_results"] = all_rows
    st.session_state["scan_days"] = max_days_used


if "scan_results" in st.session_state:
  results = st.session_state["scan_results"]
  days_used = st.session_state.get("scan_days", 60)

  if results:
    st.success(f"Found {len(results)} valid zones.")
    display_df = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    )

    tab_data, tab_chart = st.tabs(["📂 Zone Data", "📈 Zone Chart"])

    with tab_data:
      st.dataframe(display_df, use_container_width=True)

    with tab_chart:
      if include_chart:
        options = [
            f"{i+1}. {r['Symbol']} | {r['Interval']} | {r['Pattern']}"
            f" {r['Zone Type']} | {r['Zone Time']}"
            for i, r in enumerate(results)
        ]
        chosen_idx = st.selectbox(
            "Select Zone for Chart",
            range(len(options)),
            format_func=lambda i: options[i],
        )
        chosen_row = results[chosen_idx]
        yf_sym = to_yf_ticker(chosen_row["Symbol"])
        raw_c_df = fetch_interval_data(
            yf_sym, chosen_row["_iv_code"], days_used
        )
        clean_c_df = prepare_df(raw_c_df)
        if len(clean_c_df) > 10:
          st.plotly_chart(
              build_zone_chart(clean_c_df, chosen_row), use_container_width=True
          )
        else:
          st.info("या झोनसाठी पुरेसा चार्ट डेटा उपलब्ध नाही.")
      else:
        st.info("'Include Zone Chart' बंद आहे.")
  else:
    st.info("निवडलेल्या अटींनुसार सध्या कोणताही झोन आढळला नाही.")





               
