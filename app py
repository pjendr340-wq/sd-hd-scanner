from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
SYMS = ["RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS"]
TF_MAP = {"1D": ("1d", None), "1h": ("60m", None), "15m": ("15m", None), "5m": ("5m", None)}


@st.cache_data(ttl=300, show_spinner=False)
def get_df(sym: str, tf: str) -> pd.DataFrame:
  iv, rule = TF_MAP[tf]
  per = "max" if iv == "1d" else ("730d" if iv == "60m" else "60d")
  df = yf.download(sym, period=per, interval=iv, progress=False, auto_adjust=False, threads=False)
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if rule:
    df = df.resample(rule, origin="start_day").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
  return df


def scan_zones(df: pd.DataFrame, mult: int, max_w: float, thin_atr: bool, white_only: bool, pats: set[str]):
  w = df.copy()
  w["R"] = w["High"] - w["Low"]
  w["B"] = (w["Close"] - w["Open"]).abs()
  w = w[w["R"] > 0]
  if len(w) < 25:
    return []
  tr = pd.concat([(w["High"] - w["Low"]), (w["High"] - w["Close"].shift(1)).abs(), (w["Low"] - w["Close"].shift(1)).abs()], axis=1).max(axis=1)
  atr = tr.rolling(14).mean()
  cap = 0.55 if thin_atr else 0.85
  vf = {1: 0.60, 2: 0.85, 4: 1.20}.get(mult, 0.85)
  cmp = float(w["Close"].iloc[-1])
  out = []
  for i in range(16, len(w) - 2):
    a = float(atr.iloc[i] or 0)
    if a <= 0:
      continue
    c1 = w.iloc[i]
    r1 = float(c1["R"])
    if float(c1["B"]) <= 0.45 * r1:
      continue
    up1 = float(c1["Close"]) > float(c1["Open"])
    for bl in range(1, 4):
      lo = i + bl + 1
      if lo >= len(w) - 1:
        break
      base, c3 = w.iloc[i + 1 : lo], w.iloc[lo]
      r3 = float(c3["R"])
      if float(base["R"].max()) >= 0.50 * r1 or not ((base["R"] / a) <= cap).all():
        break
      if r1 < 0.50 * r3 or r3 < a * vf or float(c3["B"]) <= 0.45 * r3:
        continue
      up3 = float(c3["Close"]) > float(c3["Open"])
      buf = a * 0.15
      slc = w.iloc[i : lo + 1]
      if up3:
        zt, pat = "Demand", ("DBR" if not up1 else "RBR")
        prox, dist = round(float(base[["Open", "Close"]].max(axis=1).max()), 2), round(float(slc["Low"].min()) - buf, 2)
        if prox <= dist:
          continue
        wp = (prox - dist) / prox * 100
        fut = w.iloc[lo + 1 :]
        untested = fut.empty or (not (fut["Low"] <= prox).any() and cmp > dist)
        white = untested and (fut.empty or float(fut["Low"].min()) >= float(c3["Low"]))
      else:
        zt, pat = "Supply", ("RBD" if up1 else "DBD")
        prox, dist = round(float(base[["Open", "Close"]].min(axis=1).min()), 2), round(float(slc["High"].max()) + buf, 2)
        if dist <= prox:
          continue
        wp = (dist - prox) / dist * 100
        fut = w.iloc[lo + 1 :]
        untested = fut.empty or (not (fut["High"] >= prox).any() and cmp < dist)
        white = untested and (fut.empty or float(fut["High"].max()) <= float(c3["High"]))
      if pat not in pats or not (0.05 <= wp <= max_w) or not untested or (white_only and not white):
        continue
      mid = (prox + dist) / 2
      out.append({"pat": pat, "type": zt, "entry": prox, "sl": dist, "lo": lo, "i": i, "age": len(w) - 1 - lo, "dist_pct": round(abs(cmp - mid) / cmp * 100, 2)})
  return out


st.set_page_config(page_title="Simple S&D Scanner", layout="wide")
st.title("Simple Ravi Kumar S&D Scanner")
syms = st.text_area("Symbols", "\n".join(SYMS), height=90).splitlines()
tfs = st.multiselect("TF", list(TF_MAP), default=["1D", "1h", "15m"])
pats = set(st.multiselect("Patterns", ["DBR", "DBD", "RBR", "RBD"], default=["DBR", "DBD", "RBR", "RBD"]))
c1, c2, c3, c4 = st.columns(4)
mult = c1.selectbox("TR/ATR", [1, 2, 4], index=1)
max_w = c2.number_input("Max Width %", 0.5, 30.0, 6.0, 0.5)
cmp_pct = c3.number_input("CMP Range %", 0.0, 50.0, 10.0, 1.0)
thin_atr = c4.checkbox("Thin Boring", True)
white_only = st.checkbox("White Area Only", True)

if st.button("Scan", type="primary"):
  rows, dfs = [], {}
  for s in [x.strip().upper() for x in syms if x.strip()]:
    for tf in tfs:
      df = get_df(s, tf)
      if df.empty:
        continue
      dfs[(s, tf)] = df
      for z in scan_zones(df, mult, max_w, thin_atr, white_only, pats):
        rows.append({"sym": s, "tf": tf, **z})
  raw_cnt = len(rows)
  in_rng = [r for r in rows if cmp_pct <= 0 or r["dist_pct"] <= cmp_pct or r["age"] >= 120]
  final = in_rng if in_rng else rows
  final.sort(key=lambda x: (-x["age"], x["dist_pct"]))
  st.session_state["out"] = (final, dfs, raw_cnt)

if "out" in st.session_state:
  final, dfs, raw_cnt = st.session_state["out"]
  st.info(f"Untested Zones: {len(final)} | Raw: {raw_cnt}")
  if final:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k not in ("lo", "i")} for r in final]), use_container_width=True, hide_index=True)
    opts = [f"{i+1}. {r['sym']} [{r['tf']}] {r['pat']} E:{r['entry']} SL:{r['sl']}" for i, r in enumerate(final)]
    z = final[opts.index(st.selectbox("Chart", opts))]
    d = dfs[(z["sym"], z["tf"])].iloc[max(0, z["i"] - 12) : min(len(dfs[(z["sym"], z["tf"])]), z["lo"] + 16)]
    fig = go.Figure(go.Candlestick(x=d.index.strftime("%d %b %H:%M"), open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"]))
    fig.add_hline(y=z["entry"], line_dash="dash", line_color="orange")
    fig.add_hline(y=z["sl"], line_dash="dot", line_color="cyan")
    fig.update_layout(xaxis_rangeslider_visible=False, height=450, template="plotly_dark", title=f"{z['sym']} [{z['tf']}] {z['pat']}")
    st.plotly_chart(fig, use_container_width=True)
