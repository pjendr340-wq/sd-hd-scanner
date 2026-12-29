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
def _is_strictly_untested(
    df: pd.DataFrame,
    out_end: int,
    is_demand: bool,
    proximal: float,
    distal: float,
    base_row: pd.Series,
    eps: float = 1e-6,
) -> bool:
    if out_end + 1 >= len(df):
        return True
    fut = df.iloc[out_end + 1 :]
    if fut.empty:
        return True

    z_top = max(float(proximal), float(distal), float(base_row["High"]))
    z_bot = min(float(proximal), float(distal), float(base_row["Low"]))
    if is_demand:
        return not bool(((fut["Low"] <= z_top + eps) | (fut["Close"] <= z_top + eps)).any())
    return not bool(((fut["High"] >= z_bot - eps) | (fut["Close"] >= z_bot - eps)).any())


def _white_area_ok(
    leg_in: pd.Series,
    base_row: pd.Series,
    out_row: pd.Series,
    is_demand: bool,
    relaxed: bool = False,
) -> bool:
    b_hi, b_lo = float(base_row["High"]), float(base_row["Low"])
    o_hi, o_lo = float(out_row["High"]), float(out_row["Low"])
    l_hi, l_lo = float(leg_in["High"]), float(leg_in["Low"])
    base_rng = max(b_hi - b_lo, 1e-9)

    gap_ratio = 0.03 if relaxed else 0.10
    wick_tol = 0.015 if relaxed else 0.003
    if is_demand:
        return ((o_lo - b_hi) >= base_rng * gap_ratio) or (
            (l_lo <= b_lo * (1.0 + wick_tol)) and (o_hi > b_hi)
        )
    return ((b_lo - o_hi) >= base_rng * gap_ratio) or (
        (l_hi >= b_hi * (1.0 - wick_tol)) and (o_lo < b_lo)
    )


def _legout_ok(
    leg_in: pd.Series,
    base_row: pd.Series,
    out_row: pd.Series,
    is_demand: bool,
    min_mult: float,
    relaxed: bool = False,
) -> bool:
    in_rng = float(leg_in["Range"])
    out_rng = float(out_row["Range"])
    if out_rng < in_rng * float(min_mult):
        return False
    min_body_ratio = 0.30 if relaxed else 0.45
    if float(out_row["BodyRatio"]) < min_body_ratio:
        return False
    if is_demand:
        return float(out_row["Close"]) > float(out_row["Open"]) and float(out_row["Close"]) >= float(base_row["High"])
    return float(out_row["Close"]) < float(out_row["Open"]) and float(out_row["Close"]) <= float(base_row["Low"])


def scan_ravi_sd_zones(
    df: pd.DataFrame,
    symbol: str,
    tf: str,
    validations: list[str],
    allowed_patterns: list[str],
    base_tol: float = 0.50,
    leg_out_min_mult: float = 1.25,
    one_two_four_mult: float = 4.0,
    min_vol_ratio: float = 1.35,
    use_body_proximal: bool = False,
    dist_limit_pct: float = 10.0,
    ignore_dist: bool = False,
    preset_mode: str = "Strict",
    include_debug: bool = False,
) -> list[dict]:
    if len(df) < 15:
        return []
    df = add_indicators(df)
    val_set = set(validations)
    pat_set = set(allowed_patterns)
    cmp_price = float(df["Close"].iloc[-1])
    relaxed = preset_mode.lower() == "relaxed"
    zones = []

    for i in range(4, len(df) - 2):
        leg_in = df.iloc[i]
        base_row = df.iloc[i + 1]
        out_row = df.iloc[i + 2]

        in_rng = float(leg_in["Range"])
        base_rng = float(base_row["Range"])
        if in_rng <= 0 or base_rng > in_rng * min(base_tol, 0.65 if relaxed else 0.50):
            continue

        avg_rng = float(df["Range"].iloc[max(0, i - 20) : i].mean() or in_rng)
        leg_bull = float(leg_in["Close"]) >= float(leg_in["Open"])
        out_bull = float(out_row["Close"]) > float(out_row["Open"])
        out_bear = float(out_row["Close"]) < float(out_row["Open"])

        if out_bull and float(out_row["Close"]) >= float(base_row["High"]):
            ztype = "Demand"
            pattern = "Demand (RBR)" if leg_bull else "Demand (DBR)"
            proximal = (
                max(float(base_row["Open"]), float(base_row["Close"]))
                if use_body_proximal
                else float(base_row["High"])
            )
            distal = float(base_row["Low"])
            move_dist = float(out_row["Close"]) - proximal
        elif out_bear and float(out_row["Close"]) <= float(base_row["Low"]):
            ztype = "Supply"
            pattern = "Supply (DBD)" if not leg_bull else "Supply (RBD)"
            proximal = (
                min(float(base_row["Open"]), float(base_row["Close"]))
                if use_body_proximal
                else float(base_row["Low"])
            )
            distal = float(base_row["High"])
            move_dist = proximal - float(out_row["Close"])
        else:
            continue

        if pattern not in pat_set:
            continue
        is_demand = ztype == "Demand"

        if not _is_strictly_untested(df, i + 2, is_demand, proximal, distal, base_row):
            continue

        failed = []
        if in_rng < avg_rng * (1.02 if relaxed else 1.15):
            failed.append("LegInRange")

        vol_ratio = float(out_row.get("VolRatio", 1.0))
        if "Include Volume Spike" in val_set and vol_ratio < (min_vol_ratio * 0.85 if relaxed else min_vol_ratio):
            failed.append(f"Vol<{min_vol_ratio:.2f}x")

        if "Check wick in legin" in val_set:
            uw = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
            lw = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])
            if max(uw, lw) > in_rng * (0.60 if relaxed else 0.45):
                failed.append("WickInLegIn")

        if "Check Candle Behind Legin Covered" in val_set:
            prev_c = df.iloc[i - 1]
            if (leg_bull and float(leg_in["Close"]) <= float(prev_c["High"])) or (
                (not leg_bull) and float(leg_in["Close"]) >= float(prev_c["Low"])
            ):
                failed.append("CandleBehindLegIn")

        if "Check Legout formation" in val_set and not _legout_ok(
            leg_in, base_row, out_row, is_demand, leg_out_min_mult, relaxed=relaxed
        ):
            failed.append("LegOutFormation")

        if "Check White Area in Zone" in val_set and not _white_area_ok(
            leg_in, base_row, out_row, is_demand, relaxed=relaxed
        ):
            failed.append("WhiteArea")

        if "Include TR > ATR" in val_set and not (float(out_row["TR"]) > float(out_row["ATR"])):
            failed.append("TR>ATR")

        if "Include legout covered check" in val_set:
            fut = df.iloc[i + 3 :]
            if not fut.empty:
                z_top, z_bot = max(proximal, distal), min(proximal, distal)
                if (is_demand and float(fut["Low"].min()) <= z_top) or (
                    (not is_demand) and float(fut["High"].max()) >= z_bot
                ):
                    failed.append("LegOutCovered")

        min_risk = max(float(out_row["ATR"]) * 0.25, cmp_price * 0.002, 1e-6)
        risk = max(abs(proximal - distal), min_risk)
        rr = min(move_dist / risk, 99.9)
        if "Include one two ka four check" in val_set and rr < one_two_four_mult:
            failed.append(f"RR<{one_two_four_mult:g}")

        dist_pct = abs(cmp_price - proximal) / max(cmp_price, 1e-9) * 100.0
        if (not ignore_dist) and dist_pct > dist_limit_pct:
            failed.append(f"Dist>{dist_limit_pct:g}%")

        if failed and not include_debug:
            continue

        grade = "A+" if (not failed and vol_ratio >= 1.8 and rr >= 4.0) else ("A" if not failed else "Watch")
        zones.append(
            {
                "Grade": grade,
                "Symbol": symbol,
                "TF": tf,
                "Preset": preset_mode,
                "Fresh": "Untested",
                "Type": ztype,
                "Pattern": pattern,
                "VolRatio": round(vol_ratio, 2),
                "Status": "PASS" if not failed else "FAIL (Debug)",
                "Failed Checks": ", ".join(failed) if failed else "None",
                "RR": round(rr, 2),
                "Entry": round(proximal, 2),
                "Distal": round(distal, 2),
                "CMP": round(cmp_price, 2),
                "Dist %": round(dist_pct, 2),
                "leg_in_pos": i,
                "base_start_pos": i + 1,
                "leg_out_pos": i + 2,
                "formed_time": df.index[i + 2].strftime("%Y-%m-%d %H:%M"),
            }
        )

    return sorted(zones, key=lambda x: (x["Status"] != "PASS", x["Grade"] != "A+", -x["VolRatio"], -x["RR"]))
