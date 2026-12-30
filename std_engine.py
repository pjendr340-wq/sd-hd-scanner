import pandas as pd
import yfinance as yf

IST_TZ = "Asia/Kolkata"

NIFTY_50_SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRIDE",
    "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA",
    "TATACONSUM", "TCS", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]

NIFTY_NEXT_50_SYMBOLS = [
    "ABB", "ADANIENSOL", "ADANIGREEN", "AMBUJACEM", "BAJAJHLDNG",
    "BANKBARODA", "BPCL", "BRITANNIA", "CGPOWER", "CHOLAFIN",
    "DABUR", "DLF", "DMART", "GAIL", "GODREJCP",
    "HAVELLS", "HAL", "HYUNDAI", "ICICIPRULI", "INDHOTEL",
    "IOC", "IRCTC", "JINDALSTEL", "LICI", "LODHA",
    "LTIM", "MAZDOCK", "NAUKRI", "NHPC", "PIDILITIND",
    "PNB", "POLYCAB", "PFC", "RECLTD", "SBICARD",
    "SHREECEM", "SIEMENS", "SOLARINDS", "SUZLON", "TVSMOTOR",
    "UNITDSPR", "VBL", "VEDL", "ZENSARTECH",
]

TF_CONFIG = {
    "3m":  {"yf_interval": "1m",  "period": "5d",   "resample_rule": "3min"},
    "5m":  {"yf_interval": "5m",  "period": "30d",  "resample_rule": None},
    "10m": {"yf_interval": "5m",  "period": "30d",  "resample_rule": "10min"},
    "15m": {"yf_interval": "15m", "period": "60d",  "resample_rule": None},
    "30m": {"yf_interval": "30m", "period": "60d",  "resample_rule": None},
    "1h":  {"yf_interval": "60m", "period": "180d", "resample_rule": None},
    "2h":  {"yf_interval": "60m", "period": "180d", "resample_rule": "2h"},
}


def format_preset_text(symbols: list[str]) -> str:
    return ", ".join(symbols)


def normalize_nse_symbols(raw_text: str) -> list[str]:
    items = [s.strip().upper() for s in raw_text.replace("\n", ",").split(",") if s.strip()]
    out = []
    for sym in items:
        if sym.startswith("NSE:"):
            sym = sym.replace("NSE:", "", 1)
        if sym in {"NIFTY", "NIFTY50"}:
            out.append("^NSEI")
        elif sym in {"BANKNIFTY", "NIFTYBANK"}:
            out.append("^NSEBANK")
        elif sym.endswith(".NS") or sym.startswith("^"):
            out.append(sym)
        else:
            out.append(f"{sym}.NS")
    return list(dict.fromkeys(out))


def _to_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC").tz_convert(IST_TZ)
    else:
        idx = idx.tz_convert(IST_TZ)
    out.index = idx
    return out


def _resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    # NSE सत्र (09:15 पासून) संरेखित ठेवण्यासाठी 15m offset
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    present = {k: v for k, v in agg.items() if k in df.columns}
    res = df.resample(rule, origin="start_day", offset="15min").agg(present)
    return res.dropna(subset=["Open", "High", "Low", "Close"])


def compute_tr_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["TR"] = tr
    out["ATR"] = tr.rolling(period).mean()
    out["Range"] = out["High"] - out["Low"]
    out["Body"] = (out["Close"] - out["Open"]).abs()
    return out


def scan_zones_for_symbol(
    symbol: str,
    timeframe: str = "15m",
    max_base_candles: int = 3,
    use_atr_filter: bool = True,
    atr_mult: float = 1.5,
    max_distance_pct: float = 5.0,
) -> list[dict]:
    cfg = TF_CONFIG.get(timeframe, TF_CONFIG["15m"])
    df = yf.download(
        symbol,
        interval=cfg["yf_interval"],
        period=cfg["period"],
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        return []

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df = _to_ist_index(df)

    if cfg["resample_rule"]:
        df = _resample_ohlc(df, cfg["resample_rule"])

    if len(df) < 25:
        return []

    df = compute_tr_atr(df)
    close_price = float(df["Close"].iloc[-1])
    rows = []
    n = len(df)

    for base_len in range(1, max_base_candles + 1):
        for i in range(1, n - base_len - 1):
            leg_in = df.iloc[i - 1]
            base = df.iloc[i : i + base_len]
            leg_out = df.iloc[i + base_len]

            atr_val = float(base["ATR"].iloc[-1]) if pd.notna(base["ATR"].iloc[-1]) else 0.0
            if atr_val <= 0:
                continue

            is_boring = (base["Body"] <= 0.6 * atr_val).all() and (base["Range"] <= 1.2 * atr_val).all()
            if not is_boring:
                continue

            leg_in_up = float(leg_in["Close"]) > float(leg_in["Open"])
            leg_out_up = float(leg_out["Close"]) > float(leg_out["Open"])

            if use_atr_filter:
                leg_in_atr = float(leg_in["ATR"] or atr_val)
                leg_out_atr = float(leg_out["ATR"] or atr_val)
                if not (
                    float(leg_in["Body"]) >= atr_mult * leg_in_atr
                    and float(leg_out["Body"]) >= atr_mult * leg_out_atr
                ):
                    continue

            zone_high = float(base["High"].max())
            zone_low = float(base["Low"].min())
            zone_dt = df.index[i + base_len - 1].strftime("%Y-%m-%d %H:%M IST")
            future = df.iloc[i + base_len + 1 :]

            if leg_out_up:
                zone_type = "RBR" if leg_in_up else "DBR"
                entry_price = zone_high
                stop_loss = zone_low
                broken = (future["Low"] < stop_loss).any() if not future.empty else False
                dist_pct = ((close_price - entry_price) / entry_price) * 100 if entry_price else 0.0
            else:
                zone_type = "RBD" if leg_in_up else "DBD"
                entry_price = zone_low
                stop_loss = zone_high
                broken = (future["High"] > stop_loss).any() if not future.empty else False
                dist_pct = ((entry_price - close_price) / entry_price) * 100 if entry_price else 0.0

            if broken or abs(dist_pct) > max_distance_pct:
                continue

            rows.append({
                "Ticker": symbol.replace(".NS", ""),
                "Close Price": round(close_price, 2),
                "Zone Distance %": round(dist_pct, 2),
                "Zone Date": zone_dt,
                "Entry Price": round(entry_price, 2),
                "Stop Loss": round(stop_loss, 2),
                "Zone Type": zone_type,
                "Time Frame": timeframe,
            })

    return rows
