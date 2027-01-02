from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
N50 = [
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
NN50 = [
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
TF_MAP = {
    "1m": ("1m", "5d", None), "3m": ("1m", "5d", "3min"), "5m": ("5m", "60d", None),
    "10m": ("5m", "60d", "10min"), "15m": ("15m", "60d", None), "30m": ("15m", "60d", "30min"),
    "1h": ("60m", "730d", None), "2h": ("60m", "730d", "2h"),
}


@st.cache_data(ttl=300, show_spinner=False)
def load_df(sym, tf):
  iv, per, rule = TF_MAP[tf]
  try:
    df = yf.download(sym, period=per, interval=iv, progress=False, auto_adjust=False, threads=False)
  except Exception:
    return pd.DataFrame()
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  if not {"Open", "High", "Low", "Close"}.issubset(df.columns):
    return pd.DataFrame()
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  if rule:
    df = df.resample(rule, origin="start_day").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
  return df


def find_zones(df, pats, ratio):
  if len(df) < 25:
    return []
  tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - df["Close"].shift(1)).abs(), (df["Low"] - df["Close"].shift(1)).abs()], axis=1).max(axis=1)
  atr = tr.rolling(14).mean()
  cmp = float(df["Close"].iloc[-1])
  out = []
  for i in range(20, len(df) - 3):
    a = float(atr.iloc[i] or 0)
    if a <= 0:
      continue
    prev = df.iloc[i - 6 : i]
    prev_hi, prev_lo = float(prev["High"].max()), float(prev["Low"].min())
    prev_rng = float((prev["High"] - prev["Low"]).median() or 0)

    c1, c2, c3 = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
    o1, h1, l1, cl1 = float(c1["Open"]), float(c1["High"]), float(c1["Low"]), float(c1["Close"])
    o2, h2, l2, cl2 = float(c2["Open"]), float(c2["High"]), float(c2["Low"]), float(c2["Close"])
    o3, h3, l3, cl3 = float(c3["Open"]), float(c3["High"]), float(c3["Low"]), float(c3["Close"])
    r1, r2, r3 = h1 - l1, h2 - l2, h3 - l3
    b1, b3 = abs(cl1 - o1), abs(cl3 - o3)
    if min(r1, r2, r3) <= 0 or prev_rng <= 0:
      continue

    # Anti-garbage: reject c1 trapped inside prior consolidation or weak vs recent bars
    if (h1 <= prev_hi and l1 >= prev_lo) or (r1 < 1.15 * prev_rng):
      continue

    up1, up3 = cl1 > o1, cl3 > o3
    fut = df.iloc[i + 3 :]
    imp_ok = (
        (b1 >= 0.65 * r1)
        and (r1 >= 1.4 * a)
        and (r2 <= 0.5 * r1)
        and (b3 >= 0.65 * r3)
        and (r3 >= 1.4 * a)
        and (r3 >= r1 * ratio)
    )
    if not imp_ok:
      continue

    if (not up1) and up3 and "DBR" in pats and (l1 <= o3 <= h1) and (cl3 > h1):
      pat, entry, sl = "DBR", round(max(o2, cl2), 2), round(min(l1, l2, l3) - a * 0.1, 2)
      if cmp <= sl or (not fut.empty and ((fut["Low"] <= entry).any() or (fut["Low"] < sl).any())):
        continue
    elif up1 and (not up3) and "RBD" in pats and (l1 <= o3 <= h1) and (cl3 < l1):
      pat, entry, sl = "RBD", round(min(o2, cl2), 2), round(max(h1, h2, h3) + a * 0.1, 2)
      if cmp >= sl or (not fut.empty and ((fut["High"] >= entry).any() or (fut["High"] > sl).any())):
        continue
    elif up1 and up3 and "RBR" in pats:
      pat, entry, sl = "RBR", round(max(o2, cl2), 2), round(min(l1, l2, l3) - a * 0.1, 2)
      if cmp <= sl or (not fut.empty and ((fut["Low"] <= entry).any() or (fut["Low"] < sl).any())):
        continue
    elif (not up1) and (not up3) and "DBD" in pats:
      pat, entry, sl = "DBD", round(min(o2, cl2), 2), round(max(h1, h2, h3) + a * 0.1, 2)
      if cmp >= sl or (not fut.empty and ((fut["High"] >= entry).any() or (fut["High"] > sl).any())):
        continue
    else:
      continue

    out.append({"pat": pat, "entry": entry, "sl": sl, "i": i, "age": len(df) - 1 - (i + 2), "dist_%": round(abs(cmp - entry) / cmp * 100, 2)})
  return out


st.set_page_config(page_title="4-Pattern S&D Scanner", layout="wide")
st.title("4-Pattern S&D Scanner")
mode = st.selectbox("Symbols", ["Nifty 50", "Nifty Next 50", "Both", "Custom"])
defs = N50 if mode == "Nifty 50" else NN50 if mode == "Nifty Next 50" else list(dict.fromkeys(N50 + NN50)) if mode == "Both" else ["RELIANCE.NS", "TCS.NS", "SBIN.NS"]
syms = st.text_area("Symbols (.NS)", "\n".join(defs), height=90).splitlines()
tfs = st.multiselect("Timeframes", list(TF_MAP), default=["15m", "30m", "1h", "2h"])
pats = set(st.multiselect("Patterns", ["DBR", "RBD", "DBD", "RBR"], default=["DBR", "RBD", "DBD", "RBR"]))
c1, c2, c3 = st.columns(3)
ratio = c1.number_input("C3 / C1 Min", 1.0, 5.0, 1.0, 0.1)
near_pct = c2.number_input("CMP Range %", 0.0, 100.0, 5.0, 0.5)
near_cmp = c3.checkbox("Near CMP", value=False)

if st.button("Scan", type="primary"):
  rows, dfs = [], {}
  for s in list(dict.fromkeys(x.strip().upper() for x in syms if x.strip())):
    for tf in tfs:
      df = load_df(s, tf)
      if df.empty:
        continue
      dfs[(s, tf)] = df
      for z in find_zones(df, pats, ratio):
        rows.append({"sym": s, "tf": tf, **z})
  near = [r for r in rows if near_pct == 0 or r["dist_%"] <= near_pct]
  deep_oldest = sorted(rows, key=lambda x: (-x["age"], x["dist_%"]))[:150]
  pool = near if near_cmp else (near + deep_oldest)
  final = list({(r["sym"], r["tf"], r["pat"], r["entry"], r["sl"]): r for r in pool}.values())
  final.sort(key=lambda x: (-x["age"], x["dist_%"]))
  st.session_state["res"] = (final, dfs)

if "res" in st.session_state:
  final, dfs = st.session_state["res"]
  st.write(f"Zones: {len(final)}")
  if final:
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != "i"} for r in final]), use_container_width=True, hide_index=True)
    opts = [f"{k+1}. {r['sym']} [{r['tf']}] {r['pat']} E:{r['entry']} SL:{r['sl']} (age:{r['age']})" for k, r in enumerate(final)]
    z = final[opts.index(st.selectbox("Chart", opts))]
    d_full = dfs[(z["sym"], z["tf"])]
    s_i = max(0, z["i"] - 10)
    d = d_full.iloc[s_i : z["i"] + 18]
    fig = go.Figure(go.Candlestick(x=d.index.strftime("%d %b %H:%M"), open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"]))
    b_pos = z["i"] - s_i + 1
    fig.add_vrect(x0=b_pos - 0.45, x1=b_pos + 0.45, fillcolor="rgba(255,215,0,0.25)", line_width=0)
    fig.add_hline(y=z["entry"], line_dash="dash", line_color="orange", annotation_text=f"ENTRY {z['entry']}")
    fig.add_hline(y=z["sl"], line_dash="dot", line_color="cyan", annotation_text=f"SL {z['sl']}")
    fig.update_layout(xaxis_rangeslider_visible=False, height=450, template="plotly_dark", title=f"{z['sym']} [{z['tf']}] {z['pat']}")
    st.plotly_chart(fig, use_container_width=True)
