import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from std_engine import (
    NIFTY_50_SYMBOLS,
    NIFTY_NEXT_50_SYMBOLS,
    format_preset_text,
    normalize_nse_symbols,
    scan_symbol_timeframe,
)

TF_OPTIONS = [
    ("3m", "3 मिनिट (3m)"),
    ("5m", "5 मिनिट (5m)"),
    ("10m", "10 मिनिट (10m)"),
    ("15m", "15 मिनिट (15m)"),
    ("30m", "अर्धा तास (30m)"),
    ("1h", "एक तास (1h)"),
    ("2h", "दोन तास (2h)"),
]
ALL_TF_KEYS = [k for k, _ in TF_OPTIONS]
COMBINED_SYMBOLS = list(dict.fromkeys(NIFTY_50_SYMBOLS + NIFTY_NEXT_50_SYMBOLS))

st.set_page_config(page_title="Demand-Supply Zone Scanner", layout="wide")
st.markdown("## Demand-Supply Zone Scanner")

PRESETS = {
    "Nifty 50 + Next 50": format_preset_text(COMBINED_SYMBOLS),
    "Nifty 50": format_preset_text(NIFTY_50_SYMBOLS),
    "Nifty Next 50": format_preset_text(NIFTY_NEXT_50_SYMBOLS),
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE",
}

preset_choice = st.radio("Select Script Type", list(PRESETS.keys()), horizontal=True)
raw_symbols = st.text_area("Symbols (comma-separated):", value=PRESETS[preset_choice], height=90)

max_base_candles = st.number_input("Select max_base_candles", min_value=1, max_value=6, value=1)
max_distance_pct = st.number_input("Current price to zone entry price distance in %", 0.2, 100.0, 10.0, 0.5)

st.markdown("**Time Intervals (Checkboxes)**")
tf_cols = st.columns(4)
time_intervals = []
for idx, (tf_key, tf_label) in enumerate(TF_OPTIONS):
    with tf_cols[idx % 4]:
        if st.checkbox(tf_label, value=True, key=f"tf_chk_{tf_key}"):
            time_intervals.append(tf_key)

zone_statuses = st.multiselect(
    "Select Zone Statuses (Strict Untested Only)",
    ["Untested"],
    default=["Untested"],
)
zone_types = st.multiselect(
    "Select Zone Types (4 Patterns)",
    ["RBR", "DBR", "RBD", "DBD"],
    default=["RBR", "DBR", "RBD", "DBD"],
)
validation_types = st.multiselect(
    "Select Validation Types",
    ["TR/ATR Leg", "Boring Base", "Freshness"],
    default=["TR/ATR Leg", "Boring Base", "Freshness"],
)

scan_period_days = st.slider("Select Scan period days (पूर्ण हिस्ट्री)", min_value=5, max_value=730, value=180, step=5)
strict_impulse_filter = st.checkbox("Strict Impulse Rule (0 आल्यास बंद ठेवा)", value=False)
exclude_price_touch = st.checkbox("Current Price झोनला टच केल्यास वगळा (Pre-Touch Only)", value=True)
touch_buffer_pct = st.number_input("Touch Buffer % (0 = exact touch)", 0.0, 5.0, 0.0, 0.1)
chart_bars = st.slider("Chart Candles", min_value=12, max_value=120, value=60, step=1)
include_chart = st.checkbox("Include chart", value=True)


def zone_width_pts(sel: pd.Series) -> float:
    return round(abs(float(sel["Entry Price"]) - float(sel["Stop Loss"])), 2)


def _find_zone_idx(labels: list[str], index_obj: pd.DatetimeIndex, ts_str: str, fallback: int) -> int:
    if not ts_str or index_obj is None or len(index_obj) == 0:
        return fallback
    if ts_str in labels:
        return labels.index(ts_str)
    target = pd.to_datetime(ts_str, format="%d %b %H:%M", errors="coerce")
    if pd.isna(target):
        target = pd.to_datetime(ts_str, errors="coerce")
    if pd.isna(target):
        return fallback
    naive_idx = index_obj.tz_localize(None) if getattr(index_obj, "tz", None) is not None else index_obj
    naive_target = target.tz_localize(None) if getattr(target, "tzinfo", None) is not None else target
    return int((naive_idx - naive_target).abs().argmin())


def passes_impulse_rules(df: pd.DataFrame, row: dict, max_base: int, strict: bool = False) -> bool:
    if not strict:
        return True
    if df is None or len(df) < 4:
        return False
    base_start_str = str(row.get("Base Start", "")).strip()
    if not base_start_str:
        return False

    labels = df.index.strftime("%d %b %H:%M").tolist()
    base_idx = _find_zone_idx(labels, df.index, base_start_str, -1)
    if base_idx < 1 or base_idx >= len(df):
        return False

    leg_in = df.iloc[base_idx - 1]
    in_body = float(abs(leg_in["Close"] - leg_in["Open"]))
    in_range = float(leg_in["High"] - leg_in["Low"])
    if in_range <= 0:
        return False
    in_atr = float(leg_in["ATR"]) if "ATR" in df.columns and pd.notna(leg_in["ATR"]) else 0.0
    if in_atr > 0 and in_body < 0.8 * in_atr:
        return False

    z_type = row.get("Zone Type", "")
    leg_in_up = float(leg_in["Close"]) > float(leg_in["Open"])
    leg_out_up = z_type in {"RBR", "DBR"}
    expected_in_up = z_type in {"RBR", "RBD"}
    if leg_in_up != expected_in_up:
        return False

    for b_len in range(1, max(1, int(max_base)) + 1):
        out_idx = base_idx + b_len
        if out_idx >= len(df):
            continue
        base_slice = df.iloc[base_idx:out_idx]
        leg_out = df.iloc[out_idx]

        # २री कॅन्डल: रेंज <= 0.5 * १ल्या कॅन्डलची रेंज (बॉडी जास्त असली तरी चालेल)
        base_range_max = float((base_slice["High"] - base_slice["Low"]).max())
        boring_ok = base_range_max <= 0.5 * in_range

        # ३री कॅन्डल: १ल्या कॅन्डल एवढी किंवा त्यापेक्षा मोठी
        out_body = float(abs(leg_out["Close"] - leg_out["Open"]))
        out_range = float(leg_out["High"] - leg_out["Low"])
        out_dir_ok = (float(leg_out["Close"]) > float(leg_out["Open"])) if leg_out_up else (
            float(leg_out["Close"]) < float(leg_out["Open"])
        )
        strong_out_ok = out_dir_ok and (out_body >= in_body) and (out_range >= in_range)

        if boring_ok and strong_out_ok:
            return True
    return False


