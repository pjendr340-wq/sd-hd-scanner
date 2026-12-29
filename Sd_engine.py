import numpy as np
import pandas as pd


def clean_ohlc_ist(raw_df: pd.DataFrame, is_daily: bool = False) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(cols):
        return pd.DataFrame()
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        return pd.DataFrame()

    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is None:
        idx = idx.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")

    df.index = idx
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if is_daily:
        return df
    return df.between_time("09:15", "15:29")


def resample_ohlc_ist(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if df is None or df.empty or tf == "1d":
        return df if df is not None else pd.DataFrame()
    rule_map = {
        "3m": "3min",
        "5m": "5min",
        "10m": "10min",
        "15m": "15min",
        "30m": "30min",
        "1h": "60min",
        "2h": "120min",
    }
    rule = rule_map.get(tf)
    if not rule:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    out = (
        df.resample(rule, origin="start_day", offset="15min")
        .agg(agg)
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
    return out.between_time("09:15", "15:29")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Range"] = (out["High"] - out["Low"]).clip(lower=1e-9)
    out["Body"] = (out["Close"] - out["Open"]).abs()
    out["BodyRatio"] = out["Body"] / out["Range"]
    top_body = out[["Open", "Close"]].max(axis=1)
    bot_body = out[["Open", "Close"]].min(axis=1)
    out["UpperWickRatio"] = (out["High"] - top_body) / out["Range"]
    out["LowerWickRatio"] = (bot_body - out["Low"]) / out["Range"]
    out["MaxWickRatio"] = out[["UpperWickRatio", "LowerWickRatio"]].max(axis=1)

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
    out["ATR"] = tr.rolling(14, min_periods=1).mean()
    out["IsERC"] = (out["BodyRatio"] >= 0.55) & (out["TR"] >= out["ATR"] * 0.95)

    if "Volume" in out.columns:
        vol = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
        vol_sma = vol.rolling(20, min_periods=1).mean().replace(0, np.nan)
        out["VolRatio"] = (vol / vol_sma).fillna(1.0)
    else:
        out["VolRatio"] = 1.0
    return out


def _is_strictly_untested(df, out_end, is_demand, proximal, distal, base_row, atr_val=0.0, cmp_price=0.0):
    if out_end + 1 >= len(df):
        return True
    fut = df.iloc[out_end + 1 :]
    if fut.empty:
        return True
    pad = max(float(atr_val) * 0.02, float(cmp_price) * 0.0005, 1e-6)
    z_top = max(float(proximal), float(distal), float(base_row["High"]))
    z_bot = min(float(proximal), float(distal), float(base_row["Low"]))
    if is_demand:
        touched = ((fut["Low"] <= z_top + pad) | (fut["Close"] <= z_top + pad) | (fut["Open"] <= z_top + pad)).any()
        return not bool(touched)
    touched = ((fut["High"] >= z_bot - pad) | (fut["Close"] >= z_bot - pad) | (fut["Open"] >= z_bot - pad)).any()
    return not bool(touched)


def _white_area_ok(leg_in, base_row, out_row, is_demand, relaxed=False):
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    o_hi, o_lo = float(out_row["High"]), float(out_row["Low"])
    l_hi, l_lo = float(leg_in["High"]), float(leg_in["Low"])
    base_rng = max(b_hi - b_lo, 1e-9)
    gap_ratio = 0.05 if relaxed else 0.12
    wick_tol = 0.01 if relaxed else 0.002
    if is_demand:
        return ((o_lo - b_hi) >= base_rng * gap_ratio) or ((l_lo <= b_lo * (1.0 + wick_tol)) and (o_hi > b_hi))
    return ((b_lo - o_hi) >= base_rng * gap_ratio) or ((l_hi >= b_hi * (1.0 - wick_tol)) and (o_lo < b_lo))
