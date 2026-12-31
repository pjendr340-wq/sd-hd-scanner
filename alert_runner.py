import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import requests

from std_engine import (
    NIFTY_50_SYMBOLS,
    NIFTY_NEXT_50_SYMBOLS,
    fetch_ohlc,
    normalize_nse_symbols,
    scan_symbol_timeframe,
)

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = Path("sent_alerts.json")
ALERT_TFS = ["5m", "15m", "1h"]
MAX_SCAN_SYMBOLS = 60


def load_sent_alerts(path: Path = STATE_FILE) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_sent_alerts(state: dict, path: Path = STATE_FILE) -> None:
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _format_dt_ist(ts) -> str:
    try:
        if getattr(ts, "tzinfo", None) is None:
            ts_ist = ts.replace(tzinfo=ZoneInfo("UTC")).astimezone(IST)
        else:
            ts_ist = ts.astimezone(IST)
        return ts_ist.strftime("%Y-%m-%d %H:%M IST")
    except Exception:
        return str(ts)


def get_leg_out_midpoint(df, zone_dt_str: str) -> float | None:
    """झोनच्या नंतर येणाऱ्या Leg-Out कॅन्डलचा midpoint (High + Low) / 2 काढतो."""
    if df is None or df.empty or len(df) < 3:
        return None
    target = str(zone_dt_str).strip()
    for i in range(1, len(df) - 1):
        dt_label = _format_dt_ist(df.index[i])
        if dt_label == target or dt_label.startswith(target[:16]):
            leg_out = df.iloc[i + 1]
            return (float(leg_out["High"]) + float(leg_out["Low"])) / 2.0
    return None


def reached_leg_out_half(close_price: float, midpoint: float | None, zone_type: str) -> bool:
    """किंमत Leg-Out च्या 50% (midpoint) वर किंवा त्यापलीकडे आली का ते तपासते."""
    if midpoint is None:
        return False
    zt = str(zone_type).upper()
    if zt in {"RBR", "DBR"}:
        # Demand झोन: किंमत खाली येऊन Leg-Out च्या 50% वर/खाली आली
        return close_price <= midpoint
    if zt in {"RBD", "DBD"}:
        # Supply झोन: किंमत वर जाऊन Leg-Out च्या 50% वर/खाली आली
        return close_price >= midpoint
    return False


def build_alert_key(row: dict, midpoint: float) -> str:
    return (
        f"{row['Symbol']}|{row['Time Frame']}|{row['Zone Type']}|"
        f"{row['Zone Date']}|{round(float(row['Entry Price']), 2)}|{round(midpoint, 2)}|MID50"
    )


def send_telegram_message(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=20,
    )
    return resp.ok


def run_alerts() -> None:
    sent_state = load_sent_alerts(STATE_FILE)
    raw_symbols = NIFTY_50_SYMBOLS + NIFTY_NEXT_50_SYMBOLS[: max(0, MAX_SCAN_SYMBOLS - len(NIFTY_50_SYMBOLS))]
    symbols = normalize_nse_symbols(", ".join(raw_symbols))

    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    sent_count = 0
    updated = False

    for tf in ALERT_TFS:
        for sym in symbols:
            try:
                rows, df = scan_symbol_timeframe(
                    symbol=sym,
                    timeframe=tf,
                    scan_days=60,
                    max_base_candles=3,
                    max_distance_pct=10.0,
                    zone_statuses=["Untested"],
                    zone_types=["RBR", "DBR", "RBD", "DBD"],
                    validation_types=["TR/ATR Leg", "Boring Base", "Freshness"],
                    exclude_price_touch=True,
                    touch_buffer_pct=0.0,
                )
            except Exception:
                continue

            if not rows or df is None or df.empty:
                continue

            for row in rows:
                midpoint = get_leg_out_midpoint(df, row["Zone Date"])
                close_price = float(row["Close Price"])
                entry_price = float(row["Entry Price"])
                stop_loss = float(row["Stop Loss"])

                if not reached_leg_out_half(close_price, midpoint, row["Zone Type"]):
                    continue

                alert_key = build_alert_key(row, midpoint)
                if alert_key in sent_state:
                    continue

                msg = (
                    f"Leg-Out 50% Alert ({now_ist})\n"
                    f"Stock: {row['Ticker']} | TF: {row['Time Frame']} | Type: {row['Zone Type']}\n"
                    f"Close: ₹{close_price:.2f}\n"
                    f"Leg-Out Mid (50%): ₹{midpoint:.2f}\n"
                    f"Entry: ₹{entry_price:.2f}\n"
                    f"Stop Loss: ₹{stop_loss:.2f}\n"
                    f"Status: {row['Test Status']}"
                )

                if send_telegram_message(msg):
                    sent_state[alert_key] = {
                        "sent_at": now_ist,
                        "ticker": row["Ticker"],
                        "timeframe": row["Time Frame"],
                        "zone_type": row["Zone Type"],
                        "entry": entry_price,
                        "stop_loss": stop_loss,
                        "leg_out_mid": round(midpoint, 2),
                    }
                    updated = True
                    sent_count += 1

    if updated:
        save_sent_alerts(sent_state, STATE_FILE)

    print(f"Alerts sent: {sent_count} | Total tracked keys: {len(sent_state)}")


if __name__ == "__main__":
    run_alerts()
