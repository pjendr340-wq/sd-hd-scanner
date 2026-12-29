import numpy as np
import pandas as pd


def clean_ohlc_ist(raw_df: pd.DataFrame) -> pd.DataFrame:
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
    idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
    df.index = idx
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.between_time("09:15", "15:29")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Range"] = (out["High"] - out["Low"]).clip(lower=1e-9)
    out["Body"] = (out["Close"] - out["Open"]).abs()
    out["BodyRatio"] = out["Body"] / out["Range"]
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

    if "Volume" in out.columns:
        vol = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
        vol_sma = vol.rolling(20, min_periods=1).mean().replace(0, np.nan)
        out["VolRatio"] = (vol / vol_sma).fillna(1.0)
    else:
        out["VolRatio"] = 1.0
    return out
