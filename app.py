from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
SENT_ALERTS_FILE = Path("sent_alerts.json")

SYMBOLS = [
    "RELIANCE.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS", "KOTAKBANK.NS",
    "HINDUNILVR.NS", "INFY.NS", "AXISBANK.NS", "TITAN.NS", "ADANIPORTS.NS",
    "M&M.NS", "MARUTI.NS", "HCLTECH.NS", "ITC.NS", "NTPC.NS",
]

TF_MAP = {
    "1D": ("1d", "max"),
    "1h": ("60m", "730d"),
    "15m": ("15m", "60d"),
}

NEAR_CMP_PCT = float(os.getenv("ALERT_NEAR_CMP_PCT", "1.5"))
IMPULSE_MIN_ATR = float(os.getenv("IMPULSE_MIN_ATR", "0.80"))
LEG_OUT_MIN_ATR = float(os.getenv("LEG_OUT_MIN_ATR", "1.35"))
LEG_OUT_BODY_RATIO = float(os.getenv("LEG_OUT_BODY_RATIO", "0.65"))
LEG_OUT_VS_LEG_IN = float(os.getenv("LEG_OUT_VS_LEG_IN", "1.15"))
MAX_ZONE_WIDTH_PCT = float(os.getenv("MAX_ZONE_WIDTH_PCT", "4.5"))


def load_sent() -> set[str]:
  if not SENT_ALERTS_FILE.exists():
    return set()
  try:
    data = json.loads(SENT_ALERTS_FILE.read_text(encoding="utf-8"))
    return set(str(x) for x in data) if isinstance(data, list) else set()
  except Exception:
    return set()


def save_sent(sent: set[str]) -> None:
  SENT_ALERTS_FILE.write_text(
      json.dumps(sorted(sent), indent=2, ensure_ascii=False), encoding="utf-8"
  )


def fetch_df(symbol: str, interval: str, period: str) -> pd.DataFrame:
  try:
    df = yf.download(
        symbol, period=period, interval=interval,
        progress=False, auto_adjust=False, threads=False,
    )
  except Exception:
    return pd.DataFrame()
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
  if df.index.tzinfo is not None:
    df.index = df.index.tz_convert(IST)
  return df


def atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
  tr = pd.concat([
      df["High"] - df["Low"],
      (df["High"] - df["Close"].shift(1)).abs(),
      (df["Low"] - df["Close"].shift(1)).abs(),
  ], axis=1).max(axis=1)
  return tr.rolling(n).mean()


def strong_impulse(row, atr_val: float, direction: str, min_atr: float, min_body: float = 0.55) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng < min_atr * atr_val or body < min_body * rng:
    return False
  return (c > o) if direction == "up" else (c < o)


def small_boring(row, atr_val: float, leg_in_rng: float) -> bool:
  o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
  rng = h - l
  body = abs(c - o)
  if atr_val <= 0 or rng <= 0 or rng > 0.65 * atr_val or body > 0.55 * rng:
    return False
  return not (leg_in_rng > 0 and rng > 0.65 * leg_in_rng)


def is_untested(df: pd.DataFrame, idx: int, ztype: str, prox: float, dist: float, cmp: float) -> bool:
  fut = df.iloc[idx + 1 :]
  if fut.empty:
    return True
  tol = max(abs(prox) * 1e-4, 1e-6)
  if ztype == "Supply":
    return (not bool((fut["High"] >= prox - tol).any())) and (cmp < dist - tol)
  return (not bool((fut["Low"] <= prox + tol).any())) and (cmp > dist + tol)


def find_zones(df: pd.DataFrame, tf: str) -> list[dict]:
  zones = []
  if df is None or len(df) < 25:
    return zones
  cmp_price = float(df["Close"].iloc[-1])
  atr = atr_series(df, 14)

  for i in range(15, len(df) - 1):
    a = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
    if a <= 0:
      continue
    c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
    c1_rng = float(c1["High"] - c1["Low"])
    c3_rng = float(c3["High"] - c3["Low"])
    if not small_boring(c2, a, c1_rng):
      continue

    top = max(float(c2["Open"]), float(c2["Close"]))
    bot = min(float(c2["Open"]), float(c2["Close"]))
    ts = df.index[i].strftime("%Y-%m-%d %H:%M") if hasattr(df.index[i], "strftime") else str(df.index[i])

    # फक्त c3 मोठी (Demand: DBR / RBR)
    if strong_impulse(c3, a, "up", LEG_OUT_MIN_ATR, LEG_OUT_BODY_RATIO) and c3_rng >= LEG_OUT_VS_LEG_IN * c1_rng:
      pat = "DBR" if strong_impulse(c1, a, "down", IMPULSE_MIN_ATR) else (
          "RBR" if strong_impulse(c1, a, "up", IMPULSE_MIN_ATR) else None
      )
      if pat and top > float(c2["Low"]):
        prox, dist = top, float(c2["Low"])
        w = (prox - dist) / prox * 100
        if 0.10 <= w <= MAX_ZONE_WIDTH_PCT and is_untested(df, i, "Demand", prox, dist, cmp_price):
          mid = round((prox + dist) / 2, 2)
          dist_pct = round(abs(cmp_price - mid) / cmp_price * 100, 2)
          zones.append({"tf": tf, "type": "Demand", "pat": pat, "time": ts, "prox": round(prox, 2), "dist": round(dist, 2), "mid": mid, "cmp": round(cmp_price, 2), "dist_pct": dist_pct})

    # फक्त c3 मोठी (Supply: RBD / DBD)
    if strong_impulse(c3, a, "down", LEG_OUT_MIN_ATR, LEG_OUT_BODY_RATIO) and c3_rng >= LEG_OUT_VS_LEG_IN * c1_rng:
      pat = "RBD" if strong_impulse(c1, a, "up", IMPULSE_MIN_ATR) else (
          "DBD" if strong_impulse(c1, a, "down", IMPULSE_MIN_ATR) else None
      )
      if pat and float(c2["High"]) > bot:
        prox, dist = bot, float(c2["High"])
        w = (dist - prox) / dist * 100
        if 0.10 <= w <= MAX_ZONE_WIDTH_PCT and is_untested(df, i, "Supply", prox, dist, cmp_price):
          mid = round((prox + dist) / 2, 2)
          dist_pct = round(abs(cmp_price - mid) / cmp_price * 100, 2)
          zones.append({"tf": tf, "type": "Supply", "pat": pat, "time": ts, "prox": round(prox, 2), "dist": round(dist, 2), "mid": mid, "cmp": round(cmp_price, 2), "dist_pct": dist_pct})
  return zones


def send_tg(token: str, chat_id: str, msg: str) -> bool:
  r = requests.post(
      f"https://api.telegram.org/bot{token}/sendMessage",
      json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown", "disable_web_page_preview": True},
      timeout=10,
  )
  return r.ok


def main() -> None:
  token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    print("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
    return

  sent = load_sent()
  now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
  count = 0

  for sym in SYMBOLS:
    for tf, (interval, period) in TF_MAP.items():
      df = fetch_df(sym, interval, period)
      if df.empty:
        continue
      for z in find_zones(df, tf):
        if z["dist_pct"] > NEAR_CMP_PCT:
          continue
        key = f"{sym}|{z['tf']}|{z['pat']}|{z['prox']}|{z['dist']}|{z['mid']}"
        if key in sent:
          continue
        msg = (
            f"🎯 *UNTESTED MIDPOINT ALERT*\n"
            f"• `{sym}` | `{z['tf']}` | `{z['pat']}` ({z['type']})\n"
            f"• Mid: *{z['mid']}* (P: `{z['prox']}` | D: `{z['dist']}`) | CMP: `{z['cmp']}` | Dist: `{z['dist_pct']}%` | `{z['time']}`\n"
            f"• IST: `{now_ist}`"
        )
        if send_tg(token, chat_id, msg):
          sent.add(key)
          count += 1

  if count > 0:
    save_sent(sent)
  print(f"Sent {count} Telegram alerts at {now_ist}")


if __name__ == "__main__":
  main()
