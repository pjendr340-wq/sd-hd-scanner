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


  
