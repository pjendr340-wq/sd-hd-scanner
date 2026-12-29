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


def _zone_status(df, out_end, is_demand, proximal, distal, atr_val=0.0, cmp_price=0.0) -> str:
    if out_end + 1 >= len(df):
        return "Untested"
    fut = df.iloc[out_end + 1 :]
    if fut.empty:
        return "Untested"
    pad = max(float(atr_val) * 0.02, float(cmp_price) * 0.0005, 1e-6)
    z_top = max(float(proximal), float(distal))
    z_bot = min(float(proximal), float(distal))
    if is_demand:
        if ((fut["Low"] < z_bot - pad) | (fut["Close"] < z_bot - pad)).any():
            return "Broken"
        if ((fut["Low"] <= z_top + pad) | (fut["Close"] <= z_top + pad)).any():
            return "Tested"
        return "Untested"
    if ((fut["High"] > z_top + pad) | (fut["Close"] > z_top + pad)).any():
        return "Broken"
    if ((fut["High"] >= z_bot - pad) | (fut["Close"] >= z_bot - pad)).any():
        return "Tested"
    return "Untested"


def _white_area_ok(leg_in, base_row, out_row, is_demand, relaxed=False):
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    o_hi, o_lo = float(out_row["High"]), float(out_row["Low"])
    l_hi, l_lo = float(leg_in["High"]), float(leg_in["Low"])
    base_rng = max(b_hi - b_lo, 1e-9)
    gap_ratio = 0.05 if relaxed else 0.12
    wick_tol = 0.01 if relaxed else 0.002
    if is_demand:
        return ((o_lo - b_hi) >= base_rng * gap_ratio) or (
            (l_lo <= b_lo * (1.0 + wick_tol)) and (o_hi > b_hi)
        )
    return ((b_lo - o_hi) >= base_rng * gap_ratio) or (
        (l_hi >= b_hi * (1.0 - wick_tol)) and (o_lo < b_lo)
    )


def scan_ravi_sd_zones(
    df: pd.DataFrame,
    symbol: str,
    tf: str,
    validations: list[str],
    allowed_patterns: list[str],
    max_base_candles: int = 1,
    base_tol: float = 0.50,
    dist_limit_pct: float = 10.0,
    use_dist_filter: bool = True,
    preset_mode: str = "Strict",
    min_vol_ratio: float = 1.35,
) -> list[dict]:
    if len(df) < 15:
        return []
    df = add_indicators(df)
    val_set, pat_set = set(validations), set(allowed_patterns)
    cmp_price = float(df["Close"].iloc[-1])
    relaxed = preset_mode.lower() == "relaxed"
    max_base = max(1, int(max_base_candles))
    max_wick_allowed = 0.45 if relaxed else 0.32
    zones = []

    for i in range(4, len(df) - 2):
        leg_in, base_row, out_row = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
        in_rng = float(leg_in["Range"])
        base_rng = float(base_row["Range"])
        out_rng = float(out_row["Range"])
        atr_val = max(float(out_row["ATR"]), 1e-9)

        # Leg-In बारीक, Leg-Out मोठा (आक्रमक)
        in_to_out_max = 0.88 if relaxed else 0.72
        out_to_atr_min = 0.95 if relaxed else 1.15
        if in_rng <= 0 or out_rng <= 0:
            continue
        if in_rng > out_rng * in_to_out_max:
            continue
        if out_rng < atr_val * out_to_atr_min:
            continue

        # Base (Boring) बारीक — Leg-In व Leg-Out पेक्षा लहान
        base_to_in_max = 0.95 if relaxed else 0.75
        base_to_out_max = 0.60 if relaxed else 0.45
        if base_rng > in_rng * base_to_in_max or base_rng > out_rng * base_to_out_max:
            continue

        # मोठ्या विक्सवर कात्री
        if (
            float(leg_in["MaxWickRatio"]) > max_wick_allowed
            or float(out_row["MaxWickRatio"]) > max_wick_allowed
        ):
            continue
        if float(base_row["MaxWickRatio"]) > (0.55 if relaxed else 0.42):
            continue

        leg_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        out_bull = float(out_row["Close"]) > float(out_row["Open"])
        out_bear = float(out_row["Close"]) < float(out_row["Open"])

        if out_bull and float(out_row["Close"]) >= float(base_row["High"]):
            ztype, pattern = "Demand", ("Demand (RBR)" if leg_bull else "Demand (DBR)")
            proximal, distal = float(base_row["High"]), float(base_row["Low"])
            move_dist = float(out_row["Close"]) - proximal
        elif out_bear and float(out_row["Close"]) <= float(base_row["Low"]):
            ztype, pattern = "Supply", ("Supply (DBD)" if not leg_bull else "Supply (RBD)")
            proximal, distal = float(base_row["Low"]), float(base_row["High"])
            move_dist = proximal - float(out_row["Close"])
        else:
            continue

        if pattern not in pat_set:
            continue

        # Anti-Garbage फिल्टर: leg_in च्या आधीच्या ४ कॅन्डल झोनमध्ये अडकलेल्या नसाव्यात
        prev_win = df.iloc[max(0, i - 4) : i]
        z_hi = max(proximal, distal)
        z_lo = min(proximal, distal)
        overlap_cnt = int(((prev_win["High"] >= z_lo) & (prev_win["Low"] <= z_hi)).sum())
        if overlap_cnt >= (3 if relaxed else 2):
            continue

        is_demand = ztype == "Demand"

        if not (bool(leg_in["IsERC"]) and bool(out_row["IsERC"])) and not relaxed:
            continue

        base_candles = 1
        if max_base > 1 and i > 0:
            prev_b = df.iloc[i - 1]
            if float(prev_b["Range"]) <= in_rng * (0.60 if relaxed else 0.45):
                base_candles = 2
                distal = (
                    min(distal, float(prev_b["Low"]))
                    if is_demand
                    else max(distal, float(prev_b["High"]))
                )
        if base_candles > max_base:
            continue

        tr_val = float(out_row["TR"])
        tr_ratio = tr_val / atr_val
        out_ratio = round(out_rng / max(in_rng, 1e-9), 2)

        status = _zone_status(
            df, i + 2, is_demand, proximal, distal, atr_val=atr_val, cmp_price=cmp_price
        )

        failed = []
        vol_ratio = float(out_row.get("VolRatio", 1.0))
        if "Include Volume Spike" in val_set and vol_ratio < (
            min_vol_ratio * 0.85 if relaxed else min_vol_ratio
        ):
            failed.append("Vol")
        if "Check Candle Behind Legin Covered" in val_set:
            prev_c = df.iloc[i - 1]
            if (leg_bull and float(leg_in["Close"]) <= float(prev_c["High"])) or (
                (not leg_bull) and float(leg_in["Close"]) >= float(prev_c["Low"])
            ):
                failed.append("CandleBehind")
        if "Check White Area in Zone" in val_set and not _white_area_ok(
            leg_in, base_row, out_row, is_demand, relaxed
        ):
            failed.append("WhiteArea")
        if "Check Legout formation" in val_set and float(out_row["BodyRatio"]) < (
            0.45 if relaxed else 0.58
        ):
            failed.append("LegOut")
        if "Check wick in legin" in val_set and float(leg_in["MaxWickRatio"]) > (
            0.40 if relaxed else 0.28
        ):
            failed.append("Wick")
        if "Include time validation" in val_set and tf != "1d" and hasattr(df.index, "time"):
            t = df.index[i + 2].time()
            if not (pd.Timestamp("09:15").time() <= t <= pd.Timestamp("15:29").time()):
                failed.append("Time")
        if "Include TR > ATR" in val_set and tr_val <= atr_val * (0.95 if relaxed else 1.05):
            failed.append("TR>ATR")

        legout_count = 1
        if i + 3 < len(df):
            c3 = df.iloc[i + 3]
            if (
                is_demand
                and float(c3["Close"]) > float(c3["Open"])
                and float(c3["Range"]) >= float(out_row["Range"]) * 0.65
            ):
                legout_count = (
                    3
                    if (
                        i + 4 < len(df)
                        and float(df.iloc[i + 4]["Close"]) > float(df.iloc[i + 4]["Open"])
                    )
                    else 2
                )
            elif (
                (not is_demand)
                and float(c3["Close"]) < float(c3["Open"])
                and float(c3["Range"]) >= float(out_row["Range"]) * 0.65
            ):
                legout_count = (
                    3
                    if (
                        i + 4 < len(df)
                        and float(df.iloc[i + 4]["Close"]) < float(df.iloc[i + 4]["Open"])
                    )
                    else 2
                )

        if "Include 1 legout only" in val_set and legout_count != 1:
            failed.append("Not1Legout")
        if "Include 3 legout only" in val_set and legout_count < 3:
            failed.append("Not3Legout")

        if "Include legout covered check" in val_set and i + 3 < len(df):
            fut = df.iloc[i + 3 :]
            z_top, z_bot = max(proximal, distal), min(proximal, distal)
            if (is_demand and float(fut["Low"].min()) <= z_top) or (
                (not is_demand) and float(fut["High"].max()) >= z_bot
            ):
                failed.append("Covered")

        min_risk = max(atr_val * 0.25, cmp_price * 0.002, 1e-6)
        rr = min(move_dist / max(abs(proximal - distal), min_risk), 99.9)
        if "Include one two ka four check" in val_set and rr < 4.0:
            failed.append("RR<4")

        dist_pct = abs(cmp_price - proximal) / max(cmp_price, 1e-9) * 100.0
        if use_dist_filter and dist_pct > float(dist_limit_pct):
            failed.append("Dist")
        if failed:
            continue

        grade = "A+" if (vol_ratio >= 1.8 and rr >= 4.0 and tr_ratio >= 1.2) else "A"
        age_bars = int((len(df) - 1) - (i + 2))
        ts = df.index[i + 2]
        age_days = int(max(0, (df.index[-1] - ts).total_seconds() // 86400))
        zone_era = "Old/Deep" if age_days >= 30 else "Recent"
        time_str = (
            ts.strftime("%Y-%m-%d IST")
            if tf == "1d"
            else ts.strftime("%Y-%m-%d %H:%M IST")
        )

        zones.append(
            {
                "Grade": grade,
                "Symbol": symbol,
                "TF": tf,
                "Fresh": status,
                "Era": zone_era,
                "AgeDays": age_days,
                "AgeBars": age_bars,
                "BaseCandles": base_candles,
                "LegOuts": legout_count,
                "OutVsIn": out_ratio,
                "Type": ztype,
                "Pattern": pattern,
                "VolRatio": round(vol_ratio, 2),
                "TRRatio": round(tr_ratio, 2),
                "RR": round(rr, 2),
                "Entry": round(proximal, 2),
                "Distal": round(distal, 2),
                "CMP": round(cmp_price, 2),
                "Dist %": round(dist_pct, 2),
                "leg_in_pos": i,
                "base_start_pos": i + 1,
                "leg_out_pos": i + 2,
                "formed_time": time_str,
            }
        )

    status_rank = {"Untested": 0, "Tested": 1, "Broken": 2}
    return sorted(
        zones,
        key=lambda x: (
            status_rank.get(x["Fresh"], 9),
            x["Grade"] != "A+",
            x["Dist %"] if use_dist_filter else 0.0,
            -x["OutVsIn"],
            -x["TRRatio"],
        ),
    )
