import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sd_engine import scan_ravi_sd_zones

ALL_VALIDATIONS = [
    "Check Candle Behind Legin Covered",
    "Check White Area in Zone",
    "Check Legout formation",
    "Check wick in legin",
    "Include TR > ATR",
    "Include legout covered check",
    "Include one two ka four check",
]
ALL_PATTERNS = ["Demand (DBR)", "Demand (RBR)", "Supply (RBD)", "Supply (DBD)"]


def _init_preset_state():
    defaults = {
        "sd_preset": "Strict",
        "sd_validations": list(ALL_VALIDATIONS),
        "sd_rr_min": 4.0,
        "sd_leg_mult": 1.25,
        "sd_dist_max": 10.0,
        "sd_debug": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(mode: str):
    st.session_state["sd_preset"] = mode
    if mode == "Strict":
        st.session_state["sd_validations"] = list(ALL_VALIDATIONS)
        st.session_state["sd_rr_min"] = 4.0
        st.session_state["sd_leg_mult"] = 1.25
        st.session_state["sd_dist_max"] = 10.0
    else:
        st.session_state["sd_validations"] = [
            "Check Legout formation",
            "Check White Area in Zone",
            "Include TR > ATR",
            "Include legout covered check",
        ]
        st.session_state["sd_rr_min"] = 2.0
        st.session_state["sd_leg_mult"] = 1.05
        st.session_state["sd_dist_max"] = 20.0


def build_zone_chart(df: pd.DataFrame, zone: dict) -> go.Figure:
    in_pos, b_pos, out_pos = int(zone["leg_in_pos"]), int(zone["base_start_pos"]), int(zone["leg_out_pos"])
    start, end = max(0, in_pos - 5), min(len(df), out_pos + 15)
    sub = df.iloc[start:end].copy()
    entry, distal = float(zone["Entry"]), float(zone["Distal"])
    z_top, z_bot = max(entry, distal), min(entry, distal)
    is_dem = zone["Type"] == "Demand"

    fig = go.Figure(
        data=[go.Candlestick(x=list(range(len(sub))), open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"])]
    )
    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=max(0, b_pos - start - 0.45),
        x1=len(sub) - 0.4,
        y0=z_bot,
        y1=z_top,
        fillcolor="rgba(22, 163, 74, 0.22)" if is_dem else "rgba(220, 38, 38, 0.22)",
        line=dict(color="#15803d" if is_dem else "#b91c1c", width=2),
    )
    fig.add_hline(y=float(zone["CMP"]), line_dash="dot", annotation_text="CMP")
    fig.update_layout(
        title=f"{zone['Symbol']} ({zone['TF']}) — {zone['Pattern']} | Untested | RR {zone['RR']}",
        xaxis_rangeslider_visible=False,
        height=460,
    )
    return fig


def run_scan_and_render(symbol_dfs: dict[str, pd.DataFrame], tf: str):
    _init_preset_state()
    st.caption("Mode: Only Untested (Fresh) Zones — Tested zones are strictly excluded.")

    p1, p2, p3 = st.columns([1, 1, 2])
    if p1.button("Strict Preset", use_container_width=True):
        _apply_preset("Strict")
        st.rerun()
    if p2.button("Relaxed Preset", use_container_width=True):
        _apply_preset("Relaxed")
        st.rerun()
    include_debug = p3.toggle("Debug Mode (Failed Checks)", key="sd_debug")

    validations = st.multiselect("Validations (Ravi Sir Rules)", ALL_VALIDATIONS, key="sd_validations")
    patterns = st.multiselect("Patterns", ALL_PATTERNS, default=ALL_PATTERNS)

    c1, c2, c3 = st.columns(3)
    rr_min = c1.number_input("Min R:R (1-2-4)", min_value=1.0, max_value=10.0, step=0.5, key="sd_rr_min")
    leg_mult = c2.number_input("Leg-out Min Mult", min_value=1.0, max_value=4.0, step=0.05, key="sd_leg_mult")
    dist_max = c3.number_input("Max Dist %", min_value=1.0, max_value=50.0, step=1.0, key="sd_dist_max")

    preset_mode = st.session_state["sd_preset"]
    all_zones = []
    for sym, df in symbol_dfs.items():
        all_zones.extend(
            scan_ravi_sd_zones(
                df=df,
                symbol=sym,
                tf=tf,
                validations=validations,
                allowed_patterns=patterns,
                leg_out_min_mult=leg_mult,
                one_two_four_mult=rr_min,
                dist_limit_pct=dist_max,
                preset_mode=preset_mode,
                include_debug=include_debug,
            )
        )

    untested_zones = [
        z for z in all_zones if z.get("Fresh") == "Untested" and (z.get("Status") == "PASS" or include_debug)
    ]
    if not untested_zones:
        st.warning("कोणताही Untested झोन मिळालेला नाही.")
        return

    tbl = pd.DataFrame([{k: v for k, v in z.items() if not k.endswith("_pos")} for z in untested_zones])
    st.dataframe(tbl, use_container_width=True)

    selected = st.selectbox(
        "Chart साठी Untested झोन निवडा",
        range(len(untested_zones)),
        format_func=lambda i: (
            f"{untested_zones[i]['Symbol']} | {untested_zones[i]['Pattern']} | "
            f"{untested_zones[i]['Status']} | {untested_zones[i]['formed_time']}"
        ),
    )
    z = untested_zones[selected]
    st.plotly_chart(build_zone_chart(symbol_dfs[z["Symbol"]], z), use_container_width=True)
