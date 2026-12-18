import datetime as dt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="S&D Zone Scanner",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #ffffff; color: #111827; }
        .block-container { padding-top: 1rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESET_SYMBOLS = [
    "NSE:RELIANCE",
    "NSE:TCS",
    "NSE:HDFCBANK",
    "NSE:INFY",
    "NSE:ICICIBANK",
    "NSE:SBIN",
    "NSE:BHARTIARTL",
    "NSE:ITC",
    "NSE:LT",
    "NSE:AXISBANK",
]

TF_TO_MINUTES = {
    "1m": 1,
    "2m": 2,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "120m": 120,
}


def to_yf_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.startswith("NSE:"):
        s = s.replace("NSE:", "", 1)
    if not s.endswith(".NS") and not s.startswith("^"):
        s = f"{s}.NS"
    return s


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns={c: str(c).title() for c in out.columns})
    req = ["Open", "High", "Low", "Close"]
    if not all(c in out.columns for c in req):
        return pd.DataFrame()
    for c in req:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=req)
    out = out[(out["High"] >= out["Low"]) & (out["Close"] > 0)]
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    out["Range"] = out["High"] - out["Low"]
    out["Body"] = (out["Close"] - out["Open"]).abs()
    return out


def resample_ohlc(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    minutes = TF_TO_MINUTES.get(tf, 15)
    if minutes == 1:
        return clean_ohlc(df)
    rule = f"{minutes}min"
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    res = df.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
    return clean_ohlc(res)


@st.cache_data(ttl=180, show_spinner=False)
def fetch_data(symbol: str, tf: str, period: str = "15d") -> pd.DataFrame:
    yf_sym = to_yf_symbol(symbol)
    raw_interval = "1m" if TF_TO_MINUTES.get(tf, 15) <= 5 else "5m"
    if tf in ("60m", "120m"):
        raw_interval = "60m"
    df = yf.download(
        tickers=yf_sym,
        period=period,
        interval=raw_interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    cleaned = clean_ohlc(df)
    if cleaned.empty:
        return cleaned
    return resample_ohlc(cleaned, tf)


def evaluate_mitigation(df: pd.DataFrame, leg_out_pos: int, zone_type: str, distal: float, proximal: float) -> str:
    future = df.iloc[leg_out_pos + 1 :]
    if future.empty:
        return "Fresh Zone"

    touched = False
    if zone_type == "Demand":
        for _, row in future.iterrows():
            low = float(row["Low"])
            high = float(row["High"])
            if low <= proximal:
                touched = True
            if touched and low < distal:
                return "Stoploss"
            if touched and high >= proximal + (proximal - distal) * 2:
                return "Target"
        return "Tested" if touched else "Fresh Zone"
    else:
        for _, row in future.iterrows():
            low = float(row["Low"])
            high = float(row["High"])
            if high >= proximal:
                touched = True
            if touched and high > distal:
                return "Stoploss"
            if touched and low <= proximal - (distal - proximal) * 2:
                return "Target"
        return "Tested" if touched else "Fresh Zone"


def scan_zones_for_df(df: pd.DataFrame, symbol: str, tf: str, max_bases: int = 3) -> list[dict]:
    zones: list[dict] = []
    if df is None or len(df) < max_bases + 4:
        return zones

    n = len(df)
    for i in range(0, n - max_bases - 2):
        leg_in = df.iloc[i]
        leg_in_rng = float(leg_in["Range"])
        if leg_in_rng <= 0:
            continue

        for b_count in range(1, max_bases + 1):
            base_start = i + 1
            base_end = base_start + b_count
            leg_out_pos = base_end
            if leg_out_pos >= n:
                continue

            # Boring Base: High-Low range <= 0.75 * Leg-In range (body ignored)
            base_slice = df.iloc[base_start:base_end]
            if len(base_slice) != b_count or (base_slice["Range"] > leg_in_rng * 0.75).any():
                continue

            # Leg-Out: High-Low range strictly > Leg-In range (body ignored)
            leg_out = df.iloc[leg_out_pos]
            leg_out_rng = float(leg_out["Range"])
            if leg_out_rng <= 0 or leg_out_rng <= leg_in_rng:
                continue

            base_high = float(base_slice["High"].max())
            base_low = float(base_slice["Low"].min())
            leg_out_close = float(leg_out["Close"])
            leg_out_open = float(leg_out["Open"])
            leg_in_close = float(leg_in["Close"])
            leg_in_open = float(leg_in["Open"])

            is_bull_leg_in = leg_in_close >= leg_in_open
            is_bull_leg_out = leg_out_close > leg_out_open
            is_bear_leg_out = leg_out_close < leg_out_open

            if is_bull_leg_out:
                zone_type = "Demand"
                pattern = "RBR" if is_bull_leg_in else "DBR"
                proximal = base_high
                distal = min(base_low, float(leg_out["Low"]))
            elif is_bear_leg_out:
                zone_type = "Supply"
                pattern = "DBD" if not is_bull_leg_in else "RBD"
                proximal = base_low
                distal = max(base_high, float(leg_out["High"]))
            else:
                continue

            status = evaluate_mitigation(df, leg_out_pos, zone_type, distal, proximal)
            zones.append(
                {
                    "Symbol": symbol,
                    "TF": tf,
                    "Type": zone_type,
                    "Pattern": pattern,
                    "Status": status,
                    "Proximal": round(proximal, 2),
                    "Distal": round(distal, 2),
                    "leg_in_pos": i,
                    "base_start": base_start,
                    "base_end": base_end - 1,
                    "leg_out_pos": leg_out_pos,
                    "formed_time": df.index[leg_out_pos],
                }
            )
    return zones
def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    leg_in_pos = zone["leg_in_pos"]
    base_pos = zone["base_end"]
    leg_out_pos = zone["leg_out_pos"]

    pad_before = 12
    pad_after = 18
    start_idx = max(0, leg_in_pos - pad_before)
    end_idx = min(len(df) - 1, leg_out_pos + pad_after)
    sub = df.iloc[start_idx : end_idx + 1].copy()

    labels = [ts.strftime("%d %b %H:%M") for ts in sub.index]
    x_start = labels[max(0, leg_in_pos - start_idx)]
    x_end = labels[-1]

    is_demand = zone["Type"] == "Demand"
    fill_color = "rgba(22, 163, 74, 0.18)" if is_demand else "rgba(220, 38, 38, 0.18)"
    line_color = "#16a34a" if is_demand else "#dc2626"

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=labels,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name=zone["Symbol"],
            showlegend=False,
        )
    )

    # Translucent Proximal-Distal band
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end, x_end, x_start, x_start],
            y=[zone["Proximal"], zone["Proximal"], zone["Distal"], zone["Distal"], zone["Proximal"]],
            fill="toself",
            fillcolor=fill_color,
            line=dict(width=0),
            mode="lines",
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Solid Proximal (Entry) line
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[zone["Proximal"], zone["Proximal"]],
            mode="lines",
            line=dict(color=line_color, width=2, dash="solid"),
            showlegend=False,
            hovertemplate=f"{zone['Pattern']} Entry: ₹{zone['Proximal']}<extra></extra>",
        )
    )

    # Dotted Distal line
    fig.add_trace(
        go.Scatter(
            x=[x_start, x_end],
            y=[zone["Distal"], zone["Distal"]],
            mode="lines",
            line=dict(color=line_color, width=1.5, dash="dot"),
            showlegend=False,
            hovertemplate=f"{zone['Pattern']} Distal: ₹{zone['Distal']}<extra></extra>",
        )
    )

    x_leg_in = labels[max(0, min(len(labels) - 1, leg_in_pos - start_idx))]
    x_base = labels[max(0, min(len(labels) - 1, base_pos - start_idx))]
    x_leg_out = labels[max(0, min(len(labels) - 1, leg_out_pos - start_idx))]

    y_leg_in = float(sub["High"].iloc[max(0, min(len(sub) - 1, leg_in_pos - start_idx))])
    y_base = float(sub["Low"].iloc[max(0, min(len(sub) - 1, base_pos - start_idx))])
    y_leg_out = float(sub["High"].iloc[max(0, min(len(sub) - 1, leg_out_pos - start_idx))])

    fig.add_annotation(x=x_leg_in, y=y_leg_in, text="Leg-In", showarrow=False, yshift=14, font=dict(size=10, color="#111827"))
    fig.add_annotation(x=x_base, y=y_base, text="Base", showarrow=False, yshift=-14, font=dict(size=10, color="#374151"))
    fig.add_annotation(x=x_leg_out, y=y_leg_out, text="Leg-Out", showarrow=False, yshift=14, font=dict(size=10, color="#111827"))

    fig.add_annotation(
        x=x_end,
        y=zone["Proximal"],
        text=f"Entry ₹{zone['Proximal']}",
        xanchor="left",
        yanchor="middle",
        showarrow=False,
        font=dict(size=10, color="#ffffff"),
        bgcolor="#16a34a" if is_demand else "#dc2626",
        borderpad=2,
    )

    fig.update_xaxes(type="category", rangeslider_visible=False)
    fig.update_yaxes(side="right")
    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=8, r=85, t=28, b=28),
        title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} {zone['Type']} [{zone['Status']}]",
    )
    return fig


st.title("NSE Supply & Demand Scanner")

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    selected_symbols = st.multiselect("Symbols", PRESET_SYMBOLS, default=PRESET_SYMBOLS[:4])
with col2:
    tf = st.selectbox("Timeframe", list(TF_TO_MINUTES.keys()), index=5)
with col3:
    status_filter = st.selectbox(
        "Status",
        ["Fresh Zone", "Tested", "Stoploss", "Target", "All"],
        index=0,
    )

max_bases = st.slider("Max Base Candles", min_value=1, max_value=3, value=3)
scan_clicked = st.button("Scan Now", type="primary", use_container_width=True)

if "scan_results" not in st.session_state:
    st.session_state["scan_results"] = []

if scan_clicked:
    all_zones: list[dict] = []
    for sym in selected_symbols:
        df = fetch_data(sym, tf)
        if not df.empty:
            all_zones.extend(scan_zones_for_df(df, sym, tf, max_bases=max_bases))
    st.session_state["scan_results"] = all_zones

zones = st.session_state["scan_results"]
if status_filter != "All":
    filtered = [z for z in zones if z["Status"] == status_filter]
else:
    filtered = zones

st.caption(f"Showing {len(filtered)} zone(s)")

if filtered:
    table_rows = [
        {k: v for k, v in z.items() if k not in ("leg_in_pos", "base_start", "base_end", "leg_out_pos")}
        for z in filtered
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    options = [
        f"{idx}: {z['Symbol']} | {z['Pattern']} {z['Type']} | Entry ₹{z['Proximal']}"
        for idx, z in enumerate(filtered)
    ]
    choice = st.selectbox("Select Zone to Chart", options)
    chosen_idx = int(choice.split(":", 1)[0])
    chosen_zone = filtered[chosen_idx]

    df_chart = fetch_data(chosen_zone["Symbol"], chosen_zone["TF"])
    if not df_chart.empty:
        fig = build_zone_chart(df_chart, chosen_zone)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
