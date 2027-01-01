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
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRID",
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

TF_META = {
    "3m":  {"yf_interval": "1m",  "max_days": 5,   "resample": "3min"},
    "5m":  {"yf_interval": "5m",  "max_days": 30,  "resample": None},
    "10m": {"yf_interval": "5m",  "max_days": 30,  "resample": "10min"},
    "15m": {"yf_interval": "15m", "max_days": 60,  "resample": None},
    "30m": {"yf_interval": "30m", "max_days": 60,  "resample": None},
    "1h":  {"yf_interval": "60m", "max_days": 180, "resample": None},
    "2h":  {"yf_interval": "60m", "max_days": 180, "resample": "2h"},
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
        elif sym in {"CNXFINANCE", "FINNIFTY"}:
            out.append("NIFTY_FIN_SERVICE.NS")
        elif sym.endswith(".NS") or sym.startswith("^"):
            out.append(sym)
        else:
            out.append(f"{sym}.NS")
    return list(dict.fromkeys(out))


def _to_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    idx = idx.tz_localize("UTC").tz_convert(IST_TZ) if idx.tzinfo is None else idx.tz_convert(IST_TZ)
    out.index = idx
    return out


def _resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    present = {k: v for k, v in agg.items() if k in df.columns}
    res = df.resample(rule, origin="start_day", offset="15min").agg(present)
    return res.dropna(subset=["Open", "High", "Low", "Close"])


def compute_tr_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [out["High"] - out["Low"], (out["High"] - prev_close).abs(), (out["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["TR"] = tr
    out["ATR"] = tr.rolling(period).mean()
    out["Range"] = out["High"] - out["Low"]
    out["Body"] = (out["Close"] - out["Open"]).abs()
    return out


def fetch_ohlc(symbol: str, timeframe: str = "15m", scan_days: int = 60) -> pd.DataFrame:
    meta = TF_META.get(timeframe, TF_META["15m"])
    days = max(1, min(int(scan_days), int(meta["max_days"])))
    df = yf.download(
        symbol,
        interval=meta["yf_interval"],
        period=f"{days}d",
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _to_ist_index(df.dropna(subset=["Open", "High", "Low", "Close"]).copy())
    if meta["resample"]:
        df = _resample_ohlc(df, meta["resample"])
    return compute_tr_atr(df) if not df.empty else pd.DataFrame()


def classify_zone_status(future_df: pd.DataFrame, zone_low: float, zone_high: float, zone_type: str) -> str:
    if future_df.empty:
        return "Untested"
    if zone_type in {"RBR", "DBR"}:
        if (future_df["Low"] < zone_low).any():
            return "Broken"
        return "Tested" if (future_df["Low"] <= zone_high).any() else "Untested"
    if (future_df["High"] > zone_high).any():
        return "Broken"
    return "Tested" if (future_df["High"] >= zone_low).any() else "Untested"


def is_price_touching_zone(
    close_price: float,
    last_high: float,
    last_low: float,
    zone_low: float,
    zone_high: float,
    buffer_pct: float = 0.0,
) -> bool:
    pad = ((zone_high - zone_low) * (buffer_pct / 100.0)) if buffer_pct > 0 else 0.0
    z_low, z_high = zone_low - pad, zone_high + pad
    return bool((z_low <= close_price <= z_high) or ((last_low <= z_high) and (last_high >= z_low)))


def scan_symbol_timeframe(
    symbol: str,
    timeframe: str = "15m",
    scan_days: int = 60,
    max_base_candles: int = 3,
    max_distance_pct: float = 10.0,
    zone_statuses: list[str] | None = None,
    zone_types: list[str] | None = None,
    validation_types: list[str] | None = None,
    exclude_price_touch: bool = True,
    touch_buffer_pct: float = 0.0,
    atr_mult: float = 1.5,
) -> tuple[list[dict], pd.DataFrame]:
    statuses = set(zone_statuses or ["Untested"])
    allowed_types = set(zone_types or ["RBR", "DBR", "RBD", "DBD"])
    validations = set(validation_types or ["TR/ATR Leg", "Boring Base", "Freshness"])

    df = fetch_ohlc(symbol, timeframe=timeframe, scan_days=scan_days)
    if df.empty or len(df) < 20:
        return [], df

    last_bar = df.iloc[-1]
    close_price = float(last_bar["Close"])
    last_high = float(last_bar["High"])
    last_low = float(last_bar["Low"])
    rows, n = [], len(df)

    for base_len in range(1, max_base_candles + 1):
        for i in range(1, n - base_len):
            leg_in = df.iloc[i - 1]
            base = df.iloc[i : i + base_len]
            leg_out_idx = i + base_len
            if leg_out_idx >= n:
                continue
            leg_out = df.iloc[leg_out_idx]
            atr_val = float(base["ATR"].iloc[-1]) if pd.notna(base["ATR"].iloc[-1]) else 0.0

            if "Boring Base" in validations:
                if atr_val <= 0 or not (
                    (base["Body"] <= 0.65 * atr_val).all() and (base["Range"] <= 1.25 * atr_val).all()
                ):
                    continue

            leg_in_up = float(leg_in["Close"]) > float(leg_in["Open"])
            leg_out_up = float(leg_out["Close"]) > float(leg_out["Open"])

            if "TR/ATR Leg" in validations:
                if atr_val <= 0:
                    continue
                in_atr = float(leg_in["ATR"]) if pd.notna(leg_in["ATR"]) and float(leg_in["ATR"]) > 0 else atr_val
                out_atr = float(leg_out["ATR"]) if pd.notna(leg_out["ATR"]) and float(leg_out["ATR"]) > 0 else atr_val
                if not (
                    float(leg_in["Body"]) >= atr_mult * in_atr
                    and float(leg_out["Body"]) >= atr_mult * out_atr
                ):
                    continue

            zone_high = float(base["High"].max())
            zone_low = float(base["Low"].min())

            if exclude_price_touch and is_price_touching_zone(
                close_price, last_high, last_low, zone_low, zone_high, touch_buffer_pct
            ):
                continue

            zone_width = max(zone_high - zone_low, close_price * 0.001)
            if leg_out_up:
                zone_type = "RBR" if leg_in_up else "DBR"
                entry_price = zone_high
                stop_loss = zone_low if zone_low < entry_price else (entry_price - zone_width)
                dist_pct = ((close_price - entry_price) / entry_price) * 100 if entry_price else 0.0
            else:
                zone_type = "RBD" if leg_in_up else "DBD"
                entry_price = zone_low
                stop_loss = zone_high if zone_high > entry_price else (entry_price + zone_width)
                dist_pct = ((entry_price - close_price) / entry_price) * 100 if entry_price else 0.0

            if zone_type not in allowed_types or abs(dist_pct) > max_distance_pct:
                continue

            future_df = df.iloc[leg_out_idx + 1 :]
            status = classify_zone_status(future_df, zone_low, zone_high, zone_type)
            if ("Freshness" in validations and status != "Untested") or (status not in statuses):
                continue

            sl_risk_pct = (abs(entry_price - stop_loss) / entry_price) * 100 if entry_price else 0.0

            rows.append({
                "Ticker": symbol.replace(".NS", ""),
                "Symbol": symbol,
                "Close Price": round(close_price, 2),
                "Zone Distance %": round(dist_pct, 2),
                "Zone Date": df.index[leg_out_idx - 1].strftime("%Y-%m-%d %H:%M IST"),
                "Entry Price": round(entry_price, 2),
                "Stop Loss": round(stop_loss, 2),
                "SL Risk %": round(sl_risk_pct, 2),
                "Zone Type": zone_type,
                "Time Frame": timeframe,
                "Test Status": status,
                "Leg Out Date": df.index[leg_out_idx].strftime("%Y-%m-%d %H:%M IST"),
                "Leg Out Mid": round((float(leg_out["High"]) + float(leg_out["Low"])) / 2.0, 2),
            })

    return rows, df
