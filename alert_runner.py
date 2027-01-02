import json, os, requests
from datetime import datetime
from zoneinfo import ZoneInfo
from app import N50, NN50, find_zones, load_df

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "sent_alerts.json"

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}

def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)

def send_tg(msg):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML"},
        timeout=20,
    )
    return r.ok

def main():
    state = load_state()
    changed = False
    syms = list(dict.fromkeys(N50 + NN50))
    tfs = ["15m", "30m", "1h", "2h"]
    pats = {"DBR", "RBD", "DBD", "RBR"}
    now_ist = datetime.now(IST).strftime("%d %b %Y %H:%M IST")

    for s in syms:
        for tf in tfs:
            df = load_df(s, tf)
            if df.empty or len(df) < 30:
                continue
            cmp_price = float(df["Close"].iloc[-1])
            for z in find_zones(df, pats, 1.0):
                i = z["i"]
                key = f"{s}|{tf}|{z['pat']}|{i}|{z['entry']}|{z['sl']}"
                if key in state:
                    continue

                h3, l3 = float(df["High"].iloc[i + 2]), float(df["Low"].iloc[i + 2])
                mid_c3 = round((h3 + l3) / 2, 2)
                hit_mid = (cmp_price <= mid_c3) if z["pat"] in ("DBR", "RBR") else (cmp_price >= mid_c3)
                if not hit_mid:
                    continue

                msg = (
                    f"<b>Leg-Out Mid Alert</b>\n"
                    f"Stock: <b>{s}</b> [{tf}] | <b>{z['pat']}</b>\n"
                    f"CMP: <b>{cmp_price:.2f}</b> | C3 Mid: <b>{mid_c3}</b>\n"
                    f"Entry: {z['entry']} | SL: {z['sl']}\n"
                    f"Time: {now_ist}"
                )
                if send_tg(msg):
                    state[key] = now_ist
                    changed = True

    if changed:
        save_state(state)

if __name__ == "__main__":
    main()
