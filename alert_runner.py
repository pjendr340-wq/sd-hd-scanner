import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------
# मोजके आणि सोपे अलर्ट नियम
# ---------------------------------------------------------
SYMBOLS = [
    "NSE:SBIN", "NSE:LT", "NSE:RELIANCE", "NSE:TCS", "NSE:INFY",
    "NSE:HDFCBANK", "NSE:SUNPHARMA", "NSE:ICICIBANK", "NSE:AXISBANK", "NSE:KOTAKBANK",
    "NSE:BHARTIARTL", "NSE:BAJFINANCE", "NSE:MARUTI", "NSE:M&M", "NSE:TITAN",
    "NSE:ITC", "NSE:SUNPHARMA", "NSE:HINDUNILVR", "NSE:NTPC", "NSE:POWERGRID",
]

TIMEFRAMES = {
    "3 Minutes": {"yf_interval": "1m", "resample_rule": "3min", "period": "7d"},
    "5 Minutes": {"yf_interval": "5m", "resample_rule": None, "period": "15d"},
    "10 Minutes": {"yf_interval": "5m", "resample_rule": "10min", "period": "15d"},
    "15 Minutes": {"yf_interval": "15m", "resample_rule": None, "period": "15d"},
    "30 Minutes": {"yf_interval": "30m", "resample_rule": None, "period": "30d"},
    "60 Minutes": {"yf_interval": "1h", "resample_rule": None, "period": "60d"},
    "120 Minutes": {"yf_interval": "1h", "resample_rule": "2h", "period": "90d"},
}

MAX_BASE_CANDLES = 2
BASE_TOL_RATIO = 0.60      # बेस कॅन्डलची रेंज leg-in च्या 60% पेक्षा कमी
IMP_RATIO = 0.50           # इंपल्स कॅन्डलची बॉडी किमान 50%
MAX_DISTANCE_PCT = 2.5     # CMP पासून झोन एंट्रीपर्यंत कमाल अंतर (%)
ONLY_FRESH_ZONES = True    # फक्त Fresh Zone वरच अलर्ट
MAX_ALERTS_PER_RUN = 15    # एका रनमध्ये खूप जास्त मेसेज येऊ नयेत म्हणून मर्यादा

STATE_FILE = Path("sent_alerts.json")

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "CNXFINANCE": "NIFTY_FIN_SERVICE.NS",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
}


def to_yf_symbol(raw_sym: str) -> str:
    clean = raw_sym.strip().upper()
    if ":" in clean:
        _, clean = clean.split(":", 1)
    if clean in INDEX_YF_MAP:
        return INDEX_YF_MAP[clean]
    if clean.endswith(".NS") or clean.endswith(".BO") or clean.startswith("^"):
        return clean
    return f"{clean}.NS"


def clean_ohlc(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close"]
    if not set(needed).issubset(df.columns):
        return pd.DataFrame()
    df = df[needed].dropna()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df


def fetch_data(yf_sym: str, tf_cfg: dict) -> pd.DataFrame:
    try:
        raw = yf.download(
            yf_sym,
            period=tf_cfg["period"],
            interval=tf_cfg["yf_interval"],
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        df = clean_ohlc(raw)
        if df.empty:
            return pd.DataFrame()
        if tf_cfg["resample_rule"]:
            df = df.resample(tf_cfg["resample_rule"]).agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
            }).dropna()
        return df
    except Exception as exc:
        print(f"Fetch error for {yf_sym}: {exc}")
        return pd.DataFrame()


def is_impulse(row: pd.Series, avg_range: float, bullish: bool) -> bool:
    rng = float(row["High"] - row["Low"])
    if rng <= 0 or avg_range <= 0:
        return False
    if rng < avg_range:
        return False
    body = float(row["Close"] - row["Open"]) if bullish else float(row["Open"] - row["Close"])
    if body <= 0:
        return False
    return (body / rng) >= IMP_RATIO


def find_alerts_in_df(df: pd.DataFrame, symbol: str, tf_label: str) -> list[dict]:
    alerts = []
    if len(df) < MAX_BASE_CANDLES + 15:
        return alerts

    ranges = df["High"] - df["Low"]
    avg_ranges = ranges.rolling(20, min_periods=1).mean().shift(1).fillna(ranges)
    cmp = float(df["Close"].iloc[-1])
    if cmp <= 0:
        return alerts

    for leg_in_idx in range(1, len(df) - 2):
        leg_in = df.iloc[leg_in_idx]
        leg_in_rng = float(leg_in["High"] - leg_in["Low"])
        if leg_in_rng <= 0:
            continue

        avg_rng = float(avg_ranges.iloc[leg_in_idx])
        in_bull = is_impulse(leg_in, avg_rng, bullish=True)
        in_bear = is_impulse(leg_in, avg_rng, bullish=False)
        if not (in_bull or in_bear):
            continue

        for b_cnt in range(1, MAX_BASE_CANDLES + 1):
            base_start = leg_in_idx + 1
            base_end = base_start + b_cnt
            leg_out_idx = base_end
            if leg_out_idx >= len(df):
                continue

            base_df = df.iloc[base_start:base_end]
            base_rngs = base_df["High"] - base_df["Low"]
            if (base_rngs > (BASE_TOL_RATIO * leg_in_rng)).any():
                continue

            leg_out = df.iloc[leg_out_idx]
            out_avg_rng = float(avg_ranges.iloc[leg_out_idx])
            out_bull = is_impulse(leg_out, out_avg_rng, bullish=True)
            out_bear = is_impulse(leg_out, out_avg_rng, bullish=False)

            zone_top = float(base_df["High"].max())
            zone_bottom = float(base_df["Low"].min())
            if zone_top <= zone_bottom:
                continue

            if out_bull:
                zone_type = "Demand"
                pattern = "RBR" if in_bull else "DBR"
                entry = zone_top
                sl = zone_bottom
            elif out_bear:
                zone_type = "Supply"
                pattern = "DBD" if in_bear else "RBD"
                entry = zone_bottom
                sl = zone_top
            else:
                continue

            dist_pct = abs(cmp - entry) / cmp * 100.0
            if dist_pct > MAX_DISTANCE_PCT:
                continue

            # झोन Fresh आहे की Tested/Mitigated ते तपासा
            post_df = df.iloc[leg_out_idx + 1:]
            is_fresh = True
            if not post_df.empty:
                if zone_type == "Demand":
                    if (post_df["Low"] <= zone_top).any():
                        is_fresh = False
                else:
                    if (post_df["High"] >= zone_bottom).any():
                        is_fresh = False

            if ONLY_FRESH_ZONES and not is_fresh:
                continue

            formed_str = (
                df.index[leg_out_idx].strftime("%Y-%m-%d %H:%M")
                if hasattr(df.index[leg_out_idx], "strftime")
                else str(df.index[leg_out_idx])
            )
            status_label = "Fresh Zone" if is_fresh else "Tested Zone"
            alert_key = f"{symbol}|{tf_label}|{zone_type}|{pattern}|{formed_str}"

            alerts.append({
                "key": alert_key,
                "symbol": symbol,
                "tf": tf_label,
                "type": zone_type,
                "pattern": pattern,
                "status": status_label,
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "cmp": round(cmp, 2),
                "dist_pct": round(dist_pct, 2),
                "formed_at": formed_str,
            })

    return alerts


def load_sent_keys() -> set[str]:
    if not STATE_FILE.exists():
        return set()
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return set(data.get("sent", []))
    except Exception:
        return set()


def save_sent_keys(keys: set[str]) -> None:
    # फाइल खूप मोठी होऊ नये म्हणून शेवटच्या 1000 नोंदी ठेवा
    trimmed = sorted(keys)[-1000:]
    STATE_FILE.write_text(json.dumps({"sent": trimmed}, indent=2), encoding="utf-8")


def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=20,
    )
    return resp.ok


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN किंवा TELEGRAM_CHAT_ID सापडले नाही.")

    sent_keys = load_sent_keys()
    new_alerts = []

    for raw_sym in SYMBOLS:
        yf_sym = to_yf_symbol(raw_sym)
        for tf_label, tf_cfg in TIMEFRAMES.items():
            df = fetch_data(yf_sym, tf_cfg)
            if df.empty:
                continue
            found = find_alerts_in_df(df, raw_sym, tf_label)
            for item in found:
                if item["key"] not in sent_keys:
                    new_alerts.append(item)

    # सर्वात जवळच्या झोनला प्राधान्य द्या आणि एका रनमध्ये मर्यादित पाठवा
    new_alerts.sort(key=lambda x: x["dist_pct"])
    to_send = new_alerts[:MAX_ALERTS_PER_RUN]

    sent_now = 0
    for a in to_send:
        icon = "🟢" if a["type"] == "Demand" else "🔴"
        msg = (
            f"{icon} <b>{a['type']} Zone ({a['pattern']})</b> — {a['status']}\n"
            f"<b>Stock:</b> {a['symbol']} | <b>TF:</b> {a['tf']}\n"
            f"<b>Entry:</b> {a['entry']} | <b>SL:</b> {a['sl']}\n"
            f"<b>CMP:</b> {a['cmp']} | <b>Dist:</b> {a['dist_pct']}%\n"
            f"<b>Formed:</b> {a['formed_at']}"
        )
        if send_telegram_message(token, chat_id, msg):
            sent_keys.add(a["key"])
            sent_now += 1

    if sent_now > 0:
        save_sent_keys(sent_keys)

    print(f"New matches: {len(new_alerts)}, Sent: {sent_now}")


if __name__ == "__main__":
    main()
