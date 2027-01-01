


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

def build_pattern_chart(
    df: pd.DataFrame, sym: str, tf: str, zone: dict, zoom_tight: bool = True
) -> go.Figure:
  pad_before = 12 if zoom_tight else 28
  pad_after = 12 if zoom_tight else 35
  win_start = max(0, zone["leg_in_idx"] - pad_before)
  win_end = min(len(df), zone["leg_out_idx"] + pad_after + 1)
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

  li_pos = zone["leg_in_idx"] - win_start
  bs_pos = zone["base_start_idx"] - win_start
  be_pos = zone["base_end_idx"] - win_start
  lo_pos = zone["leg_out_idx"] - win_start
  last_pos = len(x_labels) - 1

  base_slice = df.iloc[zone["base_start_idx"] : zone["base_end_idx"] + 1]
  base_low = (
      float(base_slice["Low"].min())
      if not base_slice.empty
      else min(zone["proximal"], zone["distal"])
  )
  base_high = (
      float(base_slice["High"].max())
      if not base_slice.empty
      else max(zone["proximal"], zone["distal"])
  )

  y_top = max(zone["proximal"], zone["distal"])
  y_bot = min(zone["proximal"], zone["distal"])
  is_demand = zone["type"] == "Demand"
  line_col = "#22c55e" if is_demand else "#ef4444"
  fill = "rgba(34,197,94,0.22)" if is_demand else "rgba(239,68,68,0.22)"

  fig.add_shape(
      type="rect",
      x0=bs_pos - 0.45,
      x1=be_pos + 0.45,
      y0=base_low,
      y1=base_high,
      fillcolor="rgba(250,204,21,0.24)",
      line=dict(color="#eab308", width=1.4),
  )
  fig.add_shape(
      type="rect",
      x0=bs_pos - 0.45,
      x1=last_pos,
      y0=y_bot,
      y1=y_top,
      fillcolor=fill,
      line=dict(color=line_col, width=2),
  )
  fig.add_hline(
      y=zone["proximal"],
      line_dash="dash",
      line_color="#f59e0b",
      line_width=1.5,
      annotation_text=f"ENTRY {zone['proximal']}",
      annotation_position="top left",
  )
  fig.add_hline(
      y=zone["distal"],
      line_dash="dot",
      line_color=line_col,
      line_width=1.5,
      annotation_text=f"SL {zone['distal']}",
      annotation_position="bottom left",
  )

  li_y = (
      float(sub.iloc[li_pos]["High"])
      if is_demand
      else float(sub.iloc[li_pos]["Low"])
  )
  lo_y = (
      float(sub.iloc[lo_pos]["High"])
      if is_demand
      else float(sub.iloc[lo_pos]["Low"])
  )
  fig.add_annotation(
      x=x_labels[li_pos],
      y=li_y,
      text=f"LI {zone['li_atr']}x",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#38bdf8",
      font=dict(size=11, color="#e0f2fe"),
      bgcolor="rgba(15,23,42,0.85)",
      yshift=26 if is_demand else -28,
  )
  fig.add_annotation(
      x=x_labels[lo_pos],
      y=lo_y,
      text=f"LO {zone['lo_atr']}x",
      showarrow=True,
      arrowhead=2,
      arrowcolor="#f97316",
      font=dict(size=11, color="#ffedd5"),
      bgcolor="rgba(15,23,42,0.85)",
      yshift=38 if is_demand else -40,
  )

  pat_slice = sub.iloc[max(0, li_pos - 2) : min(len(sub), lo_pos + 4)]
  y_min = min(float(pat_slice["Low"].min()), y_bot, base_low)
  y_max = max(float(pat_slice["High"].max()), y_top, base_high)
  margin = max((y_max - y_min) * 0.18, 0.5)

  fig.update_layout(
      title=(
          f"{sym} [{tf}] — {zone['pattern']} ({zone['type']}) | Entry:"
          f" {zone['proximal']} | SL: {zone['distal']} | D:{zone['dist_pct']}% |"
          f" S:{zone['strength']}"
      ),
      xaxis_rangeslider_visible=False,
      yaxis=dict(range=[y_min - margin, y_max + margin]),
      height=540,
      template="plotly_dark",
      margin=dict(l=15, r=15, t=60, b=20),
  )
  return fig


st.set_page_config(page_title="NSE S&D Pattern Chart", layout="wide")
st.title("NSE Supply & Demand — Pattern Chart Viewer (Untested Only)")

IST = ZoneInfo("Asia/Kolkata")
st.caption(f"IST: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")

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
    "Timeframes", ALL_TIMEFRAMES, default=["15m", "1h"], disabled=all_timeframes
)
active_tfs = ALL_TIMEFRAMES if all_timeframes else selected_tfs

c1, c2, c3, c4 = st.columns(4)
period = c1.selectbox("Period", ["5d", "1mo", "3mo", "6mo", "1y", "2y", "max"], index=2)
lookback = c2.number_input(
    "Lookback Candles (0=All)", min_value=0, max_value=5000, value=0, step=200
)
top_n = c3.number_input(
    "Top Zones / Stock / TF (0=All)", min_value=0, max_value=100, value=0, step=5
)
max_dist_pct = c4.number_input(
    "Max Distance % (0=All)", min_value=0.0, max_value=50.0, value=0.0, step=0.5
)

patterns = st.multiselect(
    "Patterns",
    ["RBD", "DBR", "DBD", "RBR"],
    default=["RBD", "DBR", "DBD", "RBR"],
)

f1, f2, f3, f4 = st.columns(4)
base_max = f1.selectbox("Max Base Candles", [1, 2, 3], index=2)
impulse_ratio = f2.slider("Impulse Body Ratio", 0.45, 0.80, 0.60, 0.05)
legin_atr = f3.slider("Leg-in / ATR Min", 0.6, 2.5, 1.1, 0.1)
legout_mult = f4.slider("Leg-out / Base Min", 1.5, 4.0, 2.2, 0.1)

t_chk, t_box, t_custom = st.columns([1.1, 1.5, 1.4])
use_time_filter = t_chk.checkbox("Time Filter (IST)", value=False)
timing_slot = t_box.selectbox(
    "Timing (IST)",
    [
        "09:15-15:30",
        "09:15-10:30",
        "10:30-13:30",
        "13:30-15:30",
        "Last 60m",
        "Custom",
    ],
    disabled=not use_time_filter,
)
custom_timing = t_custom.text_input(
    "Custom HH:MM-HH:MM",
    value="09:15-15:15",
    disabled=not (use_time_filter and timing_slot == "Custom"),
)

st.caption("फक्त Fresh / Untested झोनच दाखवले जातील; सर्वात जवळचे झोन वर येतील.")

if st.button("Scan & Show Pattern Chart", type="primary"):
  if not active_tfs:
    st.warning("कमीत कमी एक Timeframe निवडात वा 'All Timeframes' टिक करात.")
  else:
    symbols = list(
        dict.fromkeys(
            s.strip().upper() for s in symbols_raw.splitlines() if s.strip()
        )
    )
    timing_cfg = (
        _parse_timing_range(timing_slot, custom_timing, IST)
        if use_time_filter
        else None
    )
    results, dfs = [], {}
    total_steps = max(1, len(symbols) * len(active_tfs))
    step = 0
    progress = st.progress(0)
    for sym in symbols:
      for tf in active_tfs:
        df = fetch_ohlc(sym, tf, period)
        if not df.empty:
          dfs[(sym, tf)] = df
          zones = detect_ravi_kumar_zones(
              df,
              base_max_candles=int(base_max),
              impulse_body_ratio=impulse_ratio,
              legin_atr_mult=legin_atr,
              legout_to_base_mult=legout_mult,
              fresh_only=True,
              lookback_candles=int(lookback),
              timing_cfg=timing_cfg,
          )
          matched = [z for z in zones if z["pattern"] in patterns]
          if float(max_dist_pct) > 0:
            matched = [z for z in matched if z["dist_pct"] <= float(max_dist_pct)]
          if int(top_n) > 0:
            matched = matched[: int(top_n)]
          for z in matched:
            results.append({"Symbol": sym, "TF": tf, **z})
        step += 1
        progress.progress(step / total_steps)
    results.sort(key=lambda x: (x["dist_pct"], -x["strength"]))
    st.session_state["sd_results"] = results
    st.session_state["sd_dfs"] = dfs

results = st.session_state.get("sd_results", [])
dfs = st.session_state.get("sd_dfs", {})

if results:
  z_col, t_col = st.columns([3, 1])
  labels = [
      f"{r['Symbol']} | {r['TF']} | {r['pattern']} ({r['type']}) | {r['time']} |"
      f" D:{r['dist_pct']}% | S:{r['strength']}"
      for r in results
  ]
  selected_idx = z_col.selectbox(
      "पॅटर्न चार्ट निवडात", range(len(labels)), format_func=lambda i: labels[i]
  )
  zoom_tight = t_col.checkbox("Tight Pattern Zoom", value=True)
  chosen = results[selected_idx]
  sym, tf = chosen["Symbol"], chosen["TF"]
  st.plotly_chart(
      build_pattern_chart(
          dfs[(sym, tf)], sym, tf, chosen, zoom_tight=zoom_tight
      ),
      use_container_width=True,
  )
  table_rows = [
      {
          k: v
          for k, v in r.items()
          if k
          not in ("leg_in_idx", "base_start_idx", "base_end_idx", "leg_out_idx")
      }
      for r in results
  ]
  st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
else:
  st.info("स्कॅन केल्या उपरांत हांगा पॅटर्न चार्ट दिसतलो.")
