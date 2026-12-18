from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


NIFTY_100_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS",
    "SBIN.NS", "INFY.NS", "LICI.NS", "ITC.NS", "HINDUNILVR.NS",
    "LT.NS", "HCLTECH.NS", "BAJFINANCE.NS", "SUNPHARMA.NS", "MARUTI.NS",
    "M&M.NS", "AXISBANK.NS", "KOTAKBANK.NS", "TITAN.NS", "ULTRACEMCO.NS",
    "ONGC.NS", "NTPC.NS", "ADANIENT.NS", "ADANIPORTS.NS", "POWERGRID.NS",
    "COALINDIA.NS", "BAJAJFINSV.NS", "WIPRO.NS", "ASIANPAINT.NS", "NESTLEIND.NS",
    "TECHM.NS", "HINDZINC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "IOC.NS",
    "BPCL.NS", "VEDL.NS", "GRASIM.NS", "SBILIFE.NS", "HDFCLIFE.NS",
    "BRITANNIA.NS", "GODREJCP.NS", "DABUR.NS", "MARICO.NS", "PIDILITIND.NS",
    "CIPLA.NS", "DRREDDY.NS", "APOLLOHOSP.NS", "DIVISLAB.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "BAJAJ-AUTO.NS", "TVSMOTOR.NS", "TRENT.NS", "ZOMATO.NS",
    "INDIGO.NS", "SIEMENS.NS", "ABB.NS", "HAL.NS", "BEL.NS",
    "DLF.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "IRCTC.NS",
    "CHOLAFIN.NS", "SHRIRAMFIN.NS", "HAVELLS.NS", "AMBUJACEM.NS", "GAIL.NS",
]

TIMEFRAME_MAP: Dict[str, Tuple[str, str]] = {
    "1m": ("5d", "1m"),
    "2m": ("5d", "2m"),
    "3m": ("5d", "5m"),
    "5m": ("1mo", "5m"),
    "10m": ("1mo", "15m"),
    "15m": ("1mo", "15m"),
    "30m": ("2mo", "30m"),
    "60m": ("3mo", "60m"),
    "2h": ("6mo", "1h"),
}


@dataclass
class SDZone:
    pattern: str          # RBR, DBR, DBD, RBD
    side: str             # DEMAND or SUPPLY
    base_len: int         # 1, 2, or 3
    formed_idx: int
    formed_time: Any
    proximal: float
    distal: float
    status: str = "FRESH" # FRESH, MITIGATED, BROKEN
    mitigated_idx: Optional[int] = None
    mitigated_time: Any = None


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def apply_cooldown(mask: pd.Series, cooldown_bars: int) -> pd.Series:
    if cooldown_bars <= 0:
        return mask.fillna(False)
    out = pd.Series(False, index=mask.index)
    last_idx = None
    for i, val in enumerate(mask.fillna(False).tolist()):
        if val:
            if last_idx is None or (i - last_idx) >= cooldown_bars:
                out.iloc[i] = True
                last_idx = i
    return out


def _update_zone_mitigation(zones: List[SDZone], df: pd.DataFrame) -> None:
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    times = df.index.tolist()
    n = len(df)

    for z in zones:
        z.status = "FRESH"
        z.mitigated_idx = None
        z.mitigated_time = None
        for j in range(z.formed_idx + 1, n):
            if z.side == "DEMAND":
                if closes[j] < z.distal:
                    z.status = "BROKEN"
                    z.mitigated_idx = j
                    z.mitigated_time = times[j]
                    break
                if lows[j] <= z.proximal:
                    z.status = "MITIGATED"
                    z.mitigated_idx = j
                    z.mitigated_time = times[j]
                    break
            else:
                if closes[j] > z.distal:
                    z.status = "BROKEN"
                    z.mitigated_idx = j
                    z.mitigated_time = times[j]
                    break
                if highs[j] >= z.proximal:
                    z.status = "MITIGATED"
                    z.mitigated_idx = j
                    z.mitigated_time = times[j]
                    break


def detect_sd_arrows(
    df: pd.DataFrame,
    atr_len: int = 14,
    imp_body_ratio: float = 0.55,
    base_range_mult: float = 0.75,
    use_3leg_mode: bool = True,
    fresh_lookback: int = 20,
    cooldown_bars: int = 3,
    side_cooldown_bars: int = 5,
    allow_base_1: bool = True,
    allow_base_2: bool = True,
    allow_base_3: bool = True,
) -> Tuple[pd.DataFrame, List[SDZone]]:
    out = df.copy()
    atr = compute_atr(out, atr_len).replace(0, np.nan)

    rng = (out["High"] - out["Low"]).clip(lower=1e-5)
    body = (out["Close"] - out["Open"]).abs()
    is_bull = out["Close"] > out["Open"]
    is_bear = out["Close"] < out["Open"]

    rbr_raw = pd.Series(False, index=out.index)
    dbr_raw = pd.Series(False, index=out.index)
    dbd_raw = pd.Series(False, index=out.index)
    rbd_raw = pd.Series(False, index=out.index)

    out["Proximal"] = np.nan
    out["Distal"] = np.nan
    out["Pattern"] = ""
    out["ZoneStatus"] = ""

    candidate_zones: Dict[int, SDZone] = {}
    times = out.index.tolist()

    enabled_bases = [
        b for b, flag in ((1, allow_base_1), (2, allow_base_2), (3, allow_base_3)) if flag
    ]

    for base_len in enabled_bases:
        if use_3leg_mode:
            in_idx = 2 + base_len
            if len(out) <= in_idx + 2:
                continue

            o_in, c_in = out["Open"].shift(in_idx), out["Close"].shift(in_idx)
            r_in = rng.shift(in_idx)
            b_in = body.shift(in_idx)
            imp_in = (b_in / r_in >= imp_body_ratio) & (r_in >= atr * 0.8)

            # Boring Base: High-Low range <= 0.75 * Leg-In range (body ignored)
            base_ok = pd.Series(True, index=out.index)
            base_lows, base_highs, base_opens, base_closes = [], [], [], []
            for k in range(1, base_len + 1):
                off = in_idx - k
                rk = rng.shift(off)
                base_ok = base_ok & (rk <= r_in * base_range_mult)
                base_lows.append(out["Low"].shift(off))
                base_highs.append(out["High"].shift(off))
                base_opens.append(out["Open"].shift(off))
                base_closes.append(out["Close"].shift(off))

            c1, o1 = out["Close"].shift(2), out["Open"].shift(2)
            c2, o2 = out["Close"].shift(1), out["Open"].shift(1)
            c3, o3 = out["Close"], out["Open"]
            bull3 = (c1 > o1) & (c2 > o2) & (c3 > o3) & (c2 >= c1) & (c3 >= c2)
            bear3 = (c1 < o1) & (c2 < o2) & (c3 < o3) & (c2 <= c1) & (c3 <= c2)

            hi3 = pd.concat([out["High"].shift(2), out["High"].shift(1), out["High"]], axis=1).max(axis=1)
            lo3 = pd.concat([out["Low"].shift(2), out["Low"].shift(1), out["Low"]], axis=1).min(axis=1)
            # Leg-Out: range strictly > Leg-In range (body ignored)
            leg_out_ok = (hi3 - lo3) > r_in

            dem_prox = pd.concat(base_opens + base_closes, axis=1).max(axis=1)
            dem_dist = pd.concat(base_lows, axis=1).min(axis=1)
            sup_prox = pd.concat(base_opens + base_closes, axis=1).min(axis=1)
            sup_dist = pd.concat(base_highs, axis=1).max(axis=1)

            past_low = out["Low"].shift(1).rolling(fresh_lookback, min_periods=1).min()
            past_high = out["High"].shift(1).rolling(fresh_lookback, min_periods=1).max()
            fresh_dem = past_low >= dem_dist
            fresh_sup = past_high <= sup_dist

            valid = imp_in & base_ok & leg_out_ok
            bull_in = c_in > o_in
            bear_in = c_in < o_in

            m_rbr = valid & bull_in & bull3 & fresh_dem
            m_dbr = valid & bear_in & bull3 & fresh_dem
            m_dbd = valid & bear_in & bear3 & fresh_sup
            m_rbd = valid & bull_in & bear3 & fresh_sup
        else:
            in_idx = 1 + base_len
            if len(out) <= in_idx + 1:
                continue

            o_in, c_in = out["Open"].shift(in_idx), out["Close"].shift(in_idx)
            r_in = rng.shift(in_idx)
            b_in = body.shift(in_idx)
            imp_in = (b_in / r_in >= imp_body_ratio) & (r_in >= atr * 0.8)

            # Boring Base: High-Low range <= 0.75 * Leg-In range (body ignored)
            base_ok = pd.Series(True, index=out.index)
            base_lows, base_highs, base_opens, base_closes = [], [], [], []
            for k in range(1, base_len + 1):
                off = in_idx - k
                rk = rng.shift(off)
                base_ok = base_ok & (rk <= r_in * base_range_mult)
                base_lows.append(out["Low"].shift(off))
                base_highs.append(out["High"].shift(off))
                base_opens.append(out["Open"].shift(off))
                base_closes.append(out["Close"].shift(off))

            # Leg-Out: range strictly > Leg-In range (body ignored)
            imp_out = rng > r_in
            dem_prox = pd.concat(base_opens + base_closes, axis=1).max(axis=1)
            dem_dist = pd.concat(base_lows, axis=1).min(axis=1)
            sup_prox = pd.concat(base_opens + base_closes, axis=1).min(axis=1)
            sup_dist = pd.concat(base_highs, axis=1).max(axis=1)

            past_low = out["Low"].shift(1).rolling(fresh_lookback, min_periods=1).min()
            past_high = out["High"].shift(1).rolling(fresh_lookback, min_periods=1).max()
            fresh_dem = past_low >= dem_dist
            fresh_sup = past_high <= sup_dist

            valid = imp_in & base_ok & imp_out
            bull_in = c_in > o_in
            bear_in = c_in < o_in

            m_rbr = valid & bull_in & is_bull & fresh_dem
            m_dbr = valid & bear_in & is_bull & fresh_dem
            m_dbd = valid & bear_in & is_bear & fresh_sup
            m_rbd = valid & bull_in & is_bear & fresh_sup

        for i in np.flatnonzero(m_rbr.fillna(False).to_numpy()):
            candidate_zones[i] = SDZone("RBR", "DEMAND", base_len, i, times[i], float(dem_prox.iloc[i]), float(dem_dist.iloc[i]))
        for i in np.flatnonzero(m_dbr.fillna(False).to_numpy()):
            candidate_zones[i] = SDZone("DBR", "DEMAND", base_len, i, times[i], float(dem_prox.iloc[i]), float(dem_dist.iloc[i]))
        for i in np.flatnonzero(m_dbd.fillna(False).to_numpy()):
            candidate_zones[i] = SDZone("DBD", "SUPPLY", base_len, i, times[i], float(sup_prox.iloc[i]), float(sup_dist.iloc[i]))
        for i in np.flatnonzero(m_rbd.fillna(False).to_numpy()):
            candidate_zones[i] = SDZone("RBD", "SUPPLY", base_len, i, times[i], float(sup_prox.iloc[i]), float(sup_dist.iloc[i]))

        rbr_raw |= m_rbr.fillna(False)
        dbr_raw |= m_dbr.fillna(False)
        dbd_raw |= m_dbd.fillna(False)
        rbd_raw |= m_rbd.fillna(False)

    dem_side_ok = apply_cooldown(rbr_raw | dbr_raw, side_cooldown_bars)
    sup_side_ok = apply_cooldown(dbd_raw | rbd_raw, side_cooldown_bars)

    out["RBR"] = apply_cooldown(rbr_raw, cooldown_bars) & dem_side_ok
    out["DBR"] = apply_cooldown(dbr_raw, cooldown_bars) & dem_side_ok
    out["DBD"] = apply_cooldown(dbd_raw, cooldown_bars) & sup_side_ok
    out["RBD"] = apply_cooldown(rbd_raw, cooldown_bars) & sup_side_ok

    zones: List[SDZone] = []
    for i, z in sorted(candidate_zones.items()):
        if out[z.pattern].iloc[i]:
            out.iloc[i, out.columns.get_loc("Proximal")] = z.proximal
            out.iloc[i, out.columns.get_loc("Distal")] = z.distal
            out.iloc[i, out.columns.get_loc("Pattern")] = z.pattern
            zones.append(z)

    _update_zone_mitigation(zones, out)
    for z in zones:
        out.iloc[z.formed_idx, out.columns.get_loc("ZoneStatus")] = z.status

    return out, zones


def render_clean_sd_chart(
    df: pd.DataFrame,
    zones: List[SDZone],
    symbol: str,
    timeframe: str,
    max_zones: int = 3,
    only_fresh: bool = True,
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=symbol,
                increasing_line_color="#16a34a",
                decreasing_line_color="#dc2626",
            )
        ]
    )

    filtered = [z for z in zones if (not only_fresh or z.status == "FRESH")]
    filtered = filtered[-max_zones:]
    x_end = df.index[-1]

    for z in filtered:
        is_demand = z.side == "DEMAND"
        y_top = max(z.proximal, z.distal)
        y_bot = min(z.proximal, z.distal)
        x_start = z.formed_time

        line_color = "rgba(34, 197, 94, 0.9)" if is_demand else "rgba(239, 68, 68, 0.9)"
        fill_color = "rgba(34, 197, 94, 0.14)" if is_demand else "rgba(239, 68, 68, 0.14)"

        fig.add_trace(
            go.Scatter(
                x=[x_start, x_end, x_end, x_start, x_start],
                y=[y_bot, y_bot, y_top, y_top, y_bot],
                fill="toself",
                fillcolor=fill_color,
                line=dict(color="rgba(0,0,0,0)", width=0),
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[x_start, x_end],
                y=[z.proximal, z.proximal],
                mode="lines",
                line=dict(color=line_color, width=1.8, dash="solid"),
                showlegend=False,
                hovertemplate=f"{z.pattern} Entry: ₹{z.proximal:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[x_start, x_end],
                y=[z.distal, z.distal],
                mode="lines",
                line=dict(color=line_color, width=1.3, dash="dot"),
                showlegend=False,
                hovertemplate=f"{z.pattern} Distal: ₹{z.distal:.2f}<extra></extra>",
            )
        )

        fig.add_annotation(
            x=x_end,
            y=z.proximal,
            text=f"Entry ₹{z.proximal:.2f}",
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font=dict(size=10, color="#ffffff"),
            bgcolor="rgba(22, 163, 74, 0.88)" if is_demand else "rgba(220, 38, 38, 0.88)",
            borderpad=2,
        )

    fig.update_layout(
        title=f"{symbol} | {timeframe} (Proximal–Distal Zones)",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=520,
        margin=dict(l=10, r=105, t=45, b=25),
        hovermode="closest",
    )
    return fig


@st.cache_data(ttl=300)
def load_data(symbol: str, tf_label: str) -> pd.DataFrame:
    period, interval = TIMEFRAME_MAP[tf_label]
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if df.empty:
        return df
    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def main() -> None:
    st.set_page_config(page_title="NSE S&D Scanner", layout="wide")
    st.title("NSE Supply & Demand Scanner (Ravi R. Kumar Logic)")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        symbol = st.selectbox("Nifty 100 Stock", NIFTY_100_SYMBOLS, index=0)
    with col2:
        timeframe = st.selectbox("Timeframe", list(TIMEFRAME_MAP.keys()), index=5)
    with col3:
        max_zones = st.slider("Max Zones on Chart", 1, 6, 3)

    with st.sidebar:
        st.header("Zone Rules")
        use_3leg = st.checkbox("3-Candle Leg-Out", value=True)
        only_fresh = st.checkbox("Show Only FRESH Zones", value=True)
        allow_b1 = st.checkbox("1-Candle Base", value=True)
        allow_b2 = st.checkbox("2-Candle Base", value=True)
        allow_b3 = st.checkbox("3-Candle Base", value=True)
        cooldown_bars = st.number_input("Per-Pattern Cooldown", min_value=0, max_value=20, value=3)
        side_cooldown_bars = st.number_input("Shared Side Cooldown", min_value=0, max_value=30, value=5)
        fresh_lookback = st.number_input("Fresh Lookback Bars", min_value=5, max_value=100, value=20)

    df = load_data(symbol, timeframe)
    if df.empty:
        st.warning("डेटा मिळाला नाही. दुसरा स्टॉक किंवा टाइमफ्रेम तपासा.")
        return

    df_sig, zones = detect_sd_arrows(
        df,
        use_3leg_mode=use_3leg,
        fresh_lookback=int(fresh_lookback),
        cooldown_bars=int(cooldown_bars),
        side_cooldown_bars=int(side_cooldown_bars),
        allow_base_1=allow_b1,
        allow_base_2=allow_b2,
        allow_base_3=allow_b3,
    )

    fig = render_clean_sd_chart(
        df_sig,
        zones,
        symbol=symbol,
        timeframe=timeframe,
        max_zones=int(max_zones),
        only_fresh=only_fresh,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    rows = [
        {
            "Pattern": z.pattern,
            "Side": z.side,
            "Base": z.base_len,
            "Entry (Proximal)": round(z.proximal, 2),
            "Distal": round(z.distal, 2),
            "Status": z.status,
            "Time": str(z.formed_time),
        }
        for z in zones
        if (not only_fresh or z.status == "FRESH")
    ]
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("निवडलेल्या अटींनुसार कोणताही झोन आढळला नाही.")


if __name__ == "__main__":
    main()
# ---------------------------------------------------------
# 5. कॅन्डलस्टिक व Validation नियम
# ---------------------------------------------------------
def is_bullish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng = float(row["Range"])
    body = float(row["Close"] - row["Open"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def is_bearish_impulse_candle(row: pd.Series, avg_range: float, imp_ratio: float, relaxed: bool = False) -> bool:
    rng = float(row["Range"])
    body = float(row["Open"] - row["Close"])
    if rng <= 0 or body <= 0:
        return False
    eff_ratio = max(0.25, imp_ratio - 0.12) if relaxed else imp_ratio
    eff_range = avg_range * 0.80 if relaxed else avg_range
    return (body / rng) >= eff_ratio and rng >= eff_range


def validate_one_two_ka_four(is_demand: bool, leg_out: pd.Series, base_slice: pd.DataFrame, risk: float, mult_target: float = 3.0) -> bool:
    base_unit = max(float(base_slice["Range"].mean()), risk, 1e-9)
    legout_2x_ok = float(leg_out["Range"]) >= (1.5 * base_unit)
    impulse_move = (
        (float(leg_out["Close"]) - float(base_slice["High"].max()))
        if is_demand
        else (float(base_slice["Low"].min()) - float(leg_out["Close"]))
    )
    return bool(legout_2x_ok and impulse_move >= (mult_target * base_unit))


def validate_white_area(is_demand: bool, leg_in: pd.Series, base_slice: pd.DataFrame, leg_out: pd.Series) -> bool:
    clean_base = float(base_slice["Body"].sum()) <= (float(base_slice["Range"].sum()) * 0.70)
    if is_demand:
        return bool(float(leg_out["Close"]) > max(float(leg_in["High"]), float(base_slice["High"].max())) and clean_base)
    return bool(float(leg_out["Close"]) < min(float(leg_in["Low"]), float(base_slice["Low"].min())) and clean_base)


def evaluate_zone_status(df: pd.DataFrame, leg_out_idx: int, is_demand: bool, proximal: float, distal: float) -> str:
    future = df.iloc[leg_out_idx + 1 :]
    if future.empty:
        return "Fresh Zone"
    touched = False
    target_price = proximal + (proximal - distal) * 2 if is_demand else proximal - (distal - proximal) * 2
    for _, row in future.iterrows():
        lo, hi = float(row["Low"]), float(row["High"])
        if is_demand:
            if lo <= proximal:
                touched = True
            if touched and lo < distal:
                return "Stoploss Zone"
            if touched and hi >= target_price:
                return "Target Zone"
        else:
            if hi >= proximal:
                touched = True
            if touched and hi > distal:
                return "Stoploss Zone"
            if touched and lo <= target_price:
                return "Target Zone"
    return "Tested Zone" if touched else "Fresh Zone"


# ---------------------------------------------------------
# 6. सप्लाई / डिमांड झोन स्कॅनर (चारही पॅटर्न)
# ---------------------------------------------------------
def scan_zones_for_df(
    df: pd.DataFrame,
    display_symbol: str,
    interval_label: str,
    max_bases: int,
    base_tol: float,
    imp_ratio: float,
    dist_limit_pct: float,
    allowed_statuses: list,
    allowed_types: list,
    allowed_patterns: list,
    validations: list,
    one_two_four_mult: float,
    continuation_relax: bool = False,
):
    results = []
    if len(df) < max_bases + 10:
        return results

    df = prepare_indicators(df)
    current_price = float(df["Close"].iloc[-1])
    if current_price <= 0:
        return results

    val_set, pat_set = set(validations), set(allowed_patterns)
    only_1_leg = "Include 1 legout only" in val_set
    only_3_leg = "Include 3 legout only" in val_set

    for leg_in_idx in range(2, len(df) - 2):
        leg_in = df.iloc[leg_in_idx]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        avg_rng = float(leg_in["Avg_Range_20"])
        leg_in_bull = is_bullish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        leg_in_bear = is_bearish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=False)
        if not (leg_in_bull or leg_in_bear):
            continue

        if "Check wick in legin" in val_set:
            body_in = abs(float(leg_in["Close"] - leg_in["Open"]))
            upper_w = float(leg_in["High"]) - max(float(leg_in["Open"]), float(leg_in["Close"]))
            lower_w = min(float(leg_in["Open"]), float(leg_in["Close"])) - float(leg_in["Low"])
            if max(upper_w, lower_w) > body_in * 1.2:
                continue

        if "Include time validation" in val_set and isinstance(df.index[leg_in_idx], pd.Timestamp):
            t_min = df.index[leg_in_idx].hour * 60 + df.index[leg_in_idx].minute
            if not (555 <= t_min <= 915):
                continue

        behind_legin = df.iloc[leg_in_idx - 1]

        for b_count in range(1, max_bases + 1):
            base_start, base_end = leg_in_idx + 1, leg_in_idx + 1 + b_count
            if base_end >= len(df):
                continue

            base_slice = df.iloc[base_start:base_end]
            # Boring Base: High-Low <= base_tol * Leg-In Range (body ignored)
            if len(base_slice) != b_count or (base_slice["Range"] > leg_in_rng * base_tol).any():
                continue

            leg_out_span = 3 if (only_3_leg and not only_1_leg) else 1
            out_end = min(len(df) - 1, base_end + leg_out_span - 1)
            leg_out = df.iloc[out_end]
            leg_out_rng = float(df.iloc[base_end : out_end + 1]["High"].max() - df.iloc[base_end : out_end + 1]["Low"].min())
            if leg_out_rng <= 0 or leg_out_rng <= leg_in_rng:
                continue

            leg_out_bull = float(leg_out["Close"]) > float(leg_out["Open"])
            leg_out_bear = float(leg_out["Close"]) < float(leg_out["Open"])
            is_cont = (leg_in_bull and leg_out_bull) or (leg_in_bear and leg_out_bear)

            if is_cont and continuation_imp_relax:
                if leg_in_bull and not is_bullish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=True):
                    continue
                if leg_in_bear and not is_bearish_impulse_candle(leg_in, avg_rng, imp_ratio, relaxed=True):
                    continue

            if "Check Candle Behind Legin Covered" in val_set:
                if not (float(leg_in["High"]) > float(behind_legin["High"]) and float(leg_in["Low"]) < float(behind_legin["Low"])):
                    continue

            if "Include TR > ATR" in val_set:
                if not (float(leg_out["TR"]) > float(leg_out["ATR"])):
                    continue

            if "Check Legout formation" in val_set and leg_out_span == 3:
                out_slice = df.iloc[base_end : out_end + 1]
                if leg_out_bull and not (out_slice["Close"] >= out_slice["Open"]).all():
                    continue
                if leg_out_bear and not (out_slice["Close"] <= out_slice["Open"]).all():
                    continue

            if "Include legout covered check" in val_set and out_end + 1 < len(df):
                nxt = df.iloc[out_end + 1]
                if float(nxt["High"]) > float(leg_out["High"]) and float(nxt["Low"]) < float(leg_out["Low"]):
                    continue

            if leg_out_bull:
                ztype = "Scan Demand"
                pattern = "Demand (RBR)" if leg_in_bull else "Demand (DBR)"
                proximal = float(base_slice["High"].max())
                distal = float(min(base_slice["Low"].min(), leg_out["Low"]))
                is_demand = True
            elif leg_out_bear:
                ztype = "Scan Supply"
                pattern = "Supply (DBD)" if leg_in_bear else "Supply (RBD)"
                proximal = float(base_slice["Low"].min())
                distal = float(max(base_slice["High"].max(), leg_out["High"]))
                is_demand = False
            else:
                continue

            if ztype not in allowed_types or pattern not in pat_set:
                continue

            risk = max(abs(proximal - distal), 1e-6)
            if "Check White Area in Zone" in val_set and not validate_white_area(is_demand, leg_in, base_slice, leg_out):
                continue
            if "Include one two ka four check" in val_set and not validate_one_two_ka_four(is_demand, leg_out, base_slice, risk, one_two_four_mult):
                continue

            status = evaluate_zone_status(df, out_end, is_demand, proximal, distal)
            if status not in allowed_statuses:
                continue

            dist_pct = abs(current_price - proximal) / current_price * 100.0
            if dist_pct > dist_limit_pct:
                continue

            results.append(
                {
                    "Symbol": display_symbol,
                    "TF": interval_label,
                    "Type": "Demand" if is_demand else "Supply",
                    "Pattern": pattern,
                    "Status": status,
                    "Base": b_count,
                    "Entry": round(proximal, 2),
                    "Distal": round(distal, 2),
                    "Dist %": round(dist_pct, 2),
                    "leg_in_pos": leg_in_idx,
                    "base_end": base_end - 1,
                    "leg_out_pos": out_end,
                    "formed_time": df.index[out_end],
                }
            )
    return results


def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    start_idx = max(0, zone["leg_in_pos"] - 12)
    end_idx = min(len(df) - 1, zone["leg_out_pos"] + 18)
    sub = df.iloc[start_idx : end_idx + 1]
    labels = [ts.strftime("%d %b %H:%M") for ts in sub.index]
    x_start = labels[max(0, zone["leg_in_pos"] - start_idx)]
    x_end = labels[-1]

    is_demand = zone["Type"] == "Demand"
    line_color = "#16a34a" if is_demand else "#dc2626"
    fill_color = "rgba(22, 163, 74, 0.18)" if is_demand else "rgba(220, 38, 38, 0.18)"

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=labels,
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                showlegend=False,
            )
        ]
    )
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end, x_end, x_start, x_start],
            y=[zone["Entry"], zone["Entry"], zone["Distal"], zone["Distal"], zone["Entry"]],
            fill="toself",
            fillcolor=fill_color,
            line=dict(width=0),
            mode="lines",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[zone["Entry"], zone["Entry"]],
            mode="lines",
            line=dict(color=line_color, width=2, dash="solid"),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[zone["Distal"], zone["Distal"]],
            mode="lines",
            line=dict(color=line_color, width=1.4, dash="dot"),
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=x_end,
        y=zone["Entry"],
        text=f"Entry ₹{zone['Entry']}",
        xanchor="left",
        yanchor="middle",
        showarrow=False,
        font=dict(size=10, color="#ffffff"),
        bgcolor=line_color,
        borderpad=2,
    )
    fig.update_xaxes(type="category", rangeslider_visible=False)
    fig.update_yaxes(side="right")
    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=8, r=90, t=34, b=26),
        title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} [{zone['Status']}]",
    )
    return fig


# ---------------------------------------------------------
# 7. Scan Execution & Display
# ---------------------------------------------------------
if scan_clicked:
    raw_syms = [s.strip() for s in symbols_text.split(",") if s.strip()]
    all_rows = []
    errors = []
    for sym in raw_syms:
        yf_sym = map_to_yf_symbol(sym)
        for tf in selected_intervals:
            df, err = fetch_ohlc(yf_sym, tf, int(scan_period_days))
            if err:
                errors.append(err)
                continue
            rows = scan_zones_for_df(
                df=df,
                display_symbol=sym,
                interval_label=tf,
                max_bases=int(max_base_candles),
                base_tol=float(base_tol_ratio),
                imp_ratio=float(imp_ratio),
                dist_limit_pct=float(max_distance_pct),
                allowed_statuses=selected_statuses,
                allowed_types=selected_zone_types,
                allowed_patterns=selected_patterns,
                validations=active_validations,
                one_two_four_mult=float(one_two_four_mult),
                continuation_relax=continuation_imp_relax,
            )
            all_rows.extend(rows)
    st.session_state["scan_rows"] = all_rows
    st.session_state["scan_errors"] = errors

rows = st.session_state.get("scan_rows", [])
if only_fresh_chart:
    rows = [r for r in rows if r["Status"] == "Fresh Zone"]

st.caption(f"Showing {len(rows)} zone(s)")
if rows:
    display_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("leg_in_pos", "base_end", "leg_out_pos")} for r in rows]
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    if include_chart:
        opts = [f"{i}: {r['Symbol']} | {r['TF']} | {r['Pattern']} | Entry ₹{r['Entry']}" for i, r in enumerate(rows)]
        sel = st.selectbox("Select Zone to Chart", opts)
        chosen = rows[int(sel.split(":", 1)[0])]
        df_c, _ = fetch_ohlc(map_to_yf_symbol(chosen["Symbol"]), chosen["TF"], int(scan_period_days))
        if not df_c.empty:
            st.plotly_chart(build_zone_chart(df_c, chosen), use_container_width=True, config={"displayModeBar": False})

  
