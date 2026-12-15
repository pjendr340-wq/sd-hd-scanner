import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="SD & HD Scanner", layout="wide")

# Symbol Category Radio Buttons
symbol_group = st.radio(
    "Select Symbol Group",
    [
        "Custom Symbol", "FNO STOCKS",
        "Intraday Stocks", "Nifty50stocks",
        "Nifty100stocks", "Nifty200stocks",
        "Nifty500stocks"
    ],
    index=0,
    horizontal=True,
    label_visibility="collapsed"
)

GROUP_MAP = {
    "Custom Symbol": "NSE:NIFTY, NSE:BANKNIFTY, NSE:CNXFINANCE, NSE:RELIANCE, NSE:TCS",
    "FNO STOCKS": "NSE:RELIANCE, NSE:HDFCBANK, NSE:ICICIBANK, NSE:INFY, NSE:SBIN, NSE:AXISBANK",
    "Intraday Stocks": "NSE:TATAMOTORS, NSE:SBIN, NSE:AXISBANK, NSE:RELIANCE, NSE:LT, NSE:BHARTIARTL",
    "Nifty50stocks": "NSE:RELIANCE, NSE:TCS, NSE:HDFCBANK, NSE:ICICIBANK, NSE:INFY, NSE:HINDUNILVR, NSE:ITC, NSE:SBIN",
    "Nifty100stocks": "NSE:RELIANCE, NSE:TCS, NSE:HDFCBANK, NSE:ICICIBANK, NSE:INFY, NSE:SBIN, NSE:LT, NSE:BAJFINANCE, NSE:MARUTI, NSE:SUNPHARMA",
    "Nifty200stocks": "NSE:RELIANCE, NSE:TCS, NSE:HDFCBANK, NSE:ICICIBANK, NSE:INFY, NSE:SBIN, NSE:LT, NSE:TITAN, NSE:ADANIENT, NSE:WIPRO",
    "Nifty500stocks": "NSE:RELIANCE, NSE:TCS, NSE:HDFCBANK, NSE:ICICIBANK, NSE:INFY, NSE:SBIN, NSE:LT, NSE:NTPC, NSE:TATASTEEL, NSE:M&M"
}

symbols_text = st.text_area(
    "You can edit these symbols if needed (comma-separated):",
    value=GROUP_MAP.get(symbol_group, GROUP_MAP["Custom Symbol"]),
    height=75
)

max_base_candles = st.number_input(
    "Select max_base_candles",
    min_value=1,
    max_value=10,
    value=1,
    step=1
)

lookback_candles = st.number_input(
    "Historical candles to scan (जुने झोन शोधण्यासाठी कॅंडल्स संख्या)",
    min_value=50,
    max_value=15000,
    value=5000,
    step=250
)

distance_pct_limit = st.number_input(
    "Current price to zone entry price distance in %",
    min_value=0.1,
    max_value=100.0,
    value=10.0,
    step=0.5
)

TIME_INTERVAL_ITEMS = [
    ("3 Minutes (3m)", "3m"),
    ("5 Minutes (5m)", "5m"),
    ("10 Minutes (10m)", "10m"),
    ("15 Minutes (15m)", "15m"),
    ("30 Minutes (30m)", "30m"),
    ("60 Minutes (1h)", "1h"),
    ("120 Minutes (2h)", "2h"),
]

with st.expander("Select Time Intervals", expanded=False):
    st.write("Choose the time intervals you want to scan:")
    ti_select_all = st.checkbox("Select All", value=False, key="ti_all")
    selected_intervals = []
    for label, code in TIME_INTERVAL_ITEMS:
        default_val = True if (ti_select_all or code == "1h") else False
        checked = st.checkbox(label, value=default_val, key=f"ti_{code}")
        if checked:
            selected_intervals.append((label, code))

with st.expander("Select Zone Statuses", expanded=False):
    st.write("Choose the zone statuses you want to scan:")
    zs_select_all = st.checkbox("Select All", value=False, key="zs_all")
    st_fresh = st.checkbox("Fresh Zone", value=True, key="zs_fresh")
    st_target = st.checkbox("Target Zone", value=True if zs_select_all else False, key="zs_target")
    st_stoploss = st.checkbox("Stoploss Zone", value=True if zs_select_all else False, key="zs_stoploss")

selected_statuses = []
if st_fresh or zs_select_all:
    selected_statuses.append("Fresh Zone")
if st_target or zs_select_all:
    selected_statuses.append("Target Zone")
if st_stoploss or zs_select_all:
    selected_statuses.append("Stoploss Zone")

with st.expander("Select Zone Types", expanded=False):
    st.write("Choose the zone types you want to scan:")
    zt_select_all = st.checkbox("Select All", value=True, key="zt_all")
    scan_demand = st.checkbox("Scan Demand", value=True if zt_select_all else False, key="zt_demand")
    scan_supply = st.checkbox("Scan Supply", value=True if zt_select_all else False, key="zt_supply")

VALIDATION_OPTIONS = [
    "Check Candle Behind Legin Covered",
    "Check White Area in Zone",
    "Check Legout formation",
    "Check wick in legin",
    "Include time validation",
    "Include TR > ATR",
    "Include 1 legout only",
    "Include 3 legout only",
    "Include legout covered check",
    "Include one two ka four check"
]

with st.expander("Select Validation Types", expanded=False):
    st.write("Choose the validation types you want to scan:")
    val_select_all = st.checkbox("Select All", value=False, key="val_all")
    selected_validations = []
    for opt in VALIDATION_OPTIONS:
        checked = st.checkbox(opt, value=val_select_all, key=f"val_{opt}")
        if checked:
            selected_validations.append(opt)

scan_period_days = st.slider(
    "Select Scan period days (1h/2h साठी कमाल 730 दिवस)",
    min_value=5,
    max_value=730,
    value=730,
    step=1
)

include_chart = st.checkbox("Include chart", value=True)

def to_yf_ticker(sym_str):
    s = sym_str.strip().upper()
    if s == "NSE:NIFTY":
        return "^NSEI"
    if s == "NSE:BANKNIFTY":
        return "^NSEBANK"
    if s == "NSE:CNXFINANCE":
        return "^CNXFIN"
    if s.startswith("NSE:"):
        return s.replace("NSE:", "") + ".NS"
    if not s.endswith(".NS") and not s.startswith("^"):
        return s + ".NS"
    return s

def resample_ohlcv(df, rule_str):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    return df.resample(rule_str).agg(agg).dropna(how="all").dropna(subset=["Open", "High", "Low", "Close"])

@st.cache_data(ttl=300)
def fetch_interval_data(yf_sym, interval_code, days):
    if interval_code == "3m":
        p = f"{min(days, 30)}d"
        df_1m = yf.download(yf_sym, period=p, interval="1m", progress=False)
        return resample_ohlcv(df_1m, "3min")
    elif interval_code == "10m":
        p = f"{min(days, 60)}d"
        df_5m = yf.download(yf_sym, period=p, interval="5m", progress=False)
        return resample_ohlcv(df_5m, "10min")
    elif interval_code in ["5m", "15m", "30m"]:
        p = f"{min(days, 60)}d"
        return yf.download(yf_sym, period=p, interval=interval_code, progress=False)
    elif interval_code == "1h":
        p = f"{min(days, 730)}d"
        return yf.download(yf_sym, period=p, interval="1h", progress=False)
    elif interval_code == "2h":
        p = f"{min(days, 730)}d"
        df_1h = yf.download(yf_sym, period=p, interval="1h", progress=False)
        return resample_ohlcv(df_1h, "2h")
    else:
        p = f"{min(days, 730)}d"
        return yf.download(yf_sym, period=p, interval="1h", progress=False)

def prepare_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["TR"] = tr
    df["ATR"] = tr.rolling(14).mean()
    df["Range"] = (df["High"] - df["Low"]).replace(0, np.nan)
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["UpperWick"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["LowerWick"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    return df.dropna().reset_index(drop=True)

def passes_validations(df, i, base_end, leg_out_idx, is_demand, vals):
    leg_in_range = df["Range"].iloc[i]
    leg_in_body = df["Body"].iloc[i]
    base_slice = df.iloc[i + 1:base_end + 1]
    base_max_range = base_slice["Range"].max()

    leg_out_range = df["Range"].iloc[leg_out_idx]
    leg_out_body = df["Body"].iloc[leg_out_idx]
    leg_out_tr = df["TR"].iloc[leg_out_idx]
    leg_out_atr = df["ATR"].iloc[leg_out_idx]

    if "Check Candle Behind Legin Covered" in vals and i >= 1:
        if not (leg_in_range >= df["Range"].iloc[i - 1]):
            return False

    if "Check White Area in Zone" in vals:
        base_body_sum = base_slice["Body"].sum()
        base_range_sum = base_slice["Range"].sum()
        if base_range_sum <= 0 or (base_body_sum / base_range_sum) > 0.65:
            return False

    if "Check Legout formation" in vals:
        if not (leg_out_body >= 0.5 * leg_out_range and leg_out_range > base_max_range):
            return False

    if "Check wick in legin" in vals:
        wick_sum = df["UpperWick"].iloc[i] + df["LowerWick"].iloc[i]
        if leg_in_body <= 0 or (wick_sum / leg_in_body) > 1.5:
            return False

    if "Include time validation" in vals:
        if "Volume" in df.columns and df["Volume"].iloc[leg_out_idx] <= 0:
            return False

    if "Include TR > ATR" in vals:
        if pd.isna(leg_out_atr) or leg_out_atr <= 0 or not (leg_out_tr > leg_out_atr):
            return False

    if "Include 1 legout only" in vals:
        if leg_out_idx + 1 < len(df):
            if df["Body"].iloc[leg_out_idx + 1] >= 0.85 * leg_out_body:
                return False

    if "Include 3 legout only" in vals:
        if leg_out_idx + 2 >= len(df):
            return False
        c1 = (df["Close"].iloc[leg_out_idx] > df["Open"].iloc[leg_out_idx]) if is_demand else (df["Close"].iloc[leg_out_idx] < df["Open"].iloc[leg_out_idx])
        c2 = (df["Close"].iloc[leg_out_idx + 1] > df["Open"].iloc[leg_out_idx + 1]) if is_demand else (df["Close"].iloc[leg_out_idx + 1] < df["Open"].iloc[leg_out_idx + 1])
        c3 = (df["Close"].iloc[leg_out_idx + 2] > df["Open"].iloc[leg_out_idx + 2]) if is_demand else (df["Close"].iloc[leg_out_idx + 2] < df["Open"].iloc[leg_out_idx + 2])
        if not (c1 and c2 and c3):
            return False

    if "Include legout covered check" in vals:
        after_slice = df.iloc[leg_out_idx + 1:]
        if len(after_slice) > 0:
            if is_demand and after_slice["Low"].min() < df["Low"].iloc[leg_out_idx]:
                return False
            if (not is_demand) and after_slice["High"].max() > df["High"].iloc[leg_out_idx]:
                return False

    if "Include one two ka four check" in vals:
        if leg_in_range <= 0 or (leg_out_range < 1.5 * leg_in_range):
            return False

    return True

def scan_symbol(df, raw_sym, interval_label, interval_code, max_base, lookback, dist_limit, statuses, do_demand, do_supply, vals):
    found = []
    if len(df) < max_base + 18:
        return found

    cmp_price = float(df["Close"].iloc[-1])
    start_i = max(15, len(df) - int(lookback))
    time_col = df.columns[0]

    for i in range(start_i, len(df) - max_base - 2):
        leg_in_bull = df["Close"].iloc[i] > df["Open"].iloc[i]
        base_start = i + 1
        base_end = i + max_base
        leg_out_idx = base_end + 1
        base_slice = df.iloc[base_start:base_end + 1]

        leg_out_open = df["Open"].iloc[leg_out_idx]
        leg_out_close = df["Close"].iloc[leg_out_idx]
        after_lows = df["Low"].iloc[leg_out_idx + 1:]
        after_highs = df["High"].iloc[leg_out_idx + 1:]
        z_time_str = str(df[time_col].iloc[base_end])[:16]
        legout_time_str = str(df[time_col].iloc[leg_out_idx])[:19]

        if leg_out_close > leg_out_open and do_demand:
            z_name = "Demand (RBR)" if leg_in_bull else "Demand (DBR)"
            if not passes_validations(df, i, base_end, leg_out_idx, True, vals):
                continue

            proximal = max(base_slice["Open"].max(), base_slice["Close"].max())
            distal = min(df["Low"].iloc[i], base_slice["Low"].min(), df["Low"].iloc[leg_out_idx])
            zone_width = max(proximal - distal, 1e-4)
            target_price = proximal + (2 * zone_width)

            is_broken = len(after_lows) > 0 and after_lows.min() <= distal
            is_tested = len(after_lows) > 0 and after_lows.min() <= proximal and not is_broken

            if is_broken:
                status_label = "Stoploss Zone"
            elif is_tested and cmp_price >= target_price:
                status_label = "Target Zone"
            else:
                status_label = "Fresh Zone"

            if status_label not in statuses:
                continue

            dist_pct = ((cmp_price - proximal) / proximal) * 100
            if -5.0 <= dist_pct <= dist_limit:
                found.append({
                    "Symbol": raw_sym.strip(),
                    "Interval": interval_label,
                    "_iv_code": interval_code,
                    "Zone Time": z_time_str,
                    "Zone Type": z_name,
                    "Status": status_label,
                    "CMP": round(cmp_price, 2),
                    "Proximal": round(float(proximal), 2),
                    "Distal": round(float(distal), 2),
                    "Target": round(float(target_price), 2),
                    "Distance %": round(dist_pct, 2),
                    "_legout_date": legout_time_str,
                    "_is_demand": True
                })

        elif leg_out_close < leg_out_open and do_supply:
            z_name = "Supply (DBD)" if not leg_in_bull else "Supply (RBD)"
            if not passes_validations(df, i, base_end, leg_out_idx, False, vals):
                continue

            proximal = min(base_slice["Open"].min(), base_slice["Close"].min())
            distal = max(df["High"].iloc[i], base_slice["High"].max(), df["High"].iloc[leg_out_idx])
            zone_width = max(distal - proximal, 1e-4)
            target_price = proximal - (2 * zone_width)

            is_broken = len(after_highs) > 0 and after_highs.max() >= distal
            is_tested = len(after_highs) > 0 and after_highs.max() >= proximal and not is_broken

            if is_broken:
                status_label = "Stoploss Zone"
            elif is_tested and cmp_price <= target_price:
                status_label = "Target Zone"
            else:
                status_label = "Fresh Zone"

            if status_label not in statuses:
                continue

            dist_pct = ((proximal - cmp_price) / proximal) * 100
            if -5.0 <= dist_pct <= dist_limit:
                found.append({
                    "Symbol": raw_sym.strip(),
                    "Interval": interval_label,
                    "_iv_code": interval_code,
                    "Zone Time": z_time_str,
                    "Zone Type": z_name,
                    "Status": status_label,
                    "CMP": round(cmp_price, 2),
                    "Proximal": round(float(proximal), 2),
                    "Distal": round(float(distal), 2),
                    "Target": round(float(target_price), 2),
                    "Distance %": round(dist_pct, 2),
                    "_legout_date": legout_time_str,
                    "_is_demand": False
                })

    return found

def build_zone_chart(df, row_dict):
    time_col = df.columns[0]
    plot_df = df.copy().reset_index(drop=True)

    z_time_prefix = str(row_dict.get("Zone Time", ""))[:16]
    time_strs = plot_df[time_col].astype(str)
    matches = plot_df.index[time_strs.str.startswith(z_time_prefix)].tolist()

    if matches:
        center_idx = matches[0]
        start_idx = max(0, center_idx - 15)
        end_idx = min(len(plot_df), center_idx + 25)
        win_df = plot_df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
    else:
        win_df = plot_df.tail(40).copy().reset_index(drop=True)

    x_labels = [str(t)[5:16] for t in win_df[time_col]]

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x_labels,
        open=win_df["Open"],
        high=win_df["High"],
        low=win_df["Low"],
        close=win_df["Close"],
        increasing_line_color="#00c853",
        decreasing_line_color="#ff1744",
        name=row_dict["Symbol"]
    ))

    entry_p = float(row_dict["Proximal"])
    sl_p = float(row_dict["Distal"])
    tgt_p = float(row_dict["Target"])
    is_dem = bool(row_dict["_is_demand"])

    zone_low = min(entry_p, sl_p)
    zone_high = max(entry_p, sl_p)

    fig.add_shape(
        type="rect",
        x0=0,
        x1=max(len(x_labels) - 1, 0),
        xref="x",
        yref="y",
        y0=zone_low,
        y1=zone_high,
        fillcolor="rgba(0, 200, 83, 0.24)" if is_dem else "rgba(255, 23, 68, 0.24)",
        line=dict(width=1.2, color="#00e676" if is_dem else "#ff5252"),
        layer="below"
    )

    fig.add_hline(
        y=entry_p,
        line_dash="solid",
        line_color="#00e676",
        annotation_text=f"Entry: ₹ {entry_p}",
        annotation_position="bottom right" if is_dem else "top right"
    )
    fig.add_hline(
        y=sl_p,
        line_dash="solid",
        line_color="#ff5252",
        annotation_text=f"SL: ₹ {sl_p}",
        annotation_position="top right" if is_dem else "bottom right"
    )
    fig.add_hline(
        y=tgt_p,
        line_dash="dash",
        line_color="#40c4ff",
        annotation_text=f"Target: ₹ {tgt_p}",
        annotation_position="top left"
    )

    all_prices = list(win_df["Low"]) + list(win_df["High"]) + [entry_p, sl_p, tgt_p]
    p_min = min(all_prices)
    p_max = max(all_prices)
    pad = max((p_max - p_min) * 0.06, 0.5)

    summary_line = (
        f"<b>{row_dict['Symbol']}</b> | {row_dict['Interval']} | {row_dict['Zone Type']} | "
        f"{row_dict['Status']}<br>"
        f"Entry: ₹ {entry_p} | SL: ₹ {sl_p} | Target: ₹ {tgt_p} | Zone Time: {row_dict['Zone Time']}"
    )

    fig.update_layout(
        title=dict(text=summary_line, font=dict(size=13)),
        xaxis=dict(type="category", title="Time (Gap-free)", nticks=6, showgrid=False),
        yaxis=dict(title="Price", range=[p_min - pad, p_max + pad], fixedrange=False),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=540,
        margin=dict(l=10, r=10, t=75, b=10)
    )
    return fig

if st.button("🔍 Scan Now"):
    sym_list = [x.strip() for x in symbols_text.split(",") if x.strip()]
    if not sym_list or not selected_intervals:
        st.warning("कृपया किमान एक Symbol आणि Time Interval निवडा.")
    elif not (scan_demand or scan_supply):
        st.warning("कृपया Scan Demand किंवा Scan Supply पैकी किमान एक पर्याय निवडा.")
    elif not selected_statuses:
        st.warning("कृपया Fresh Zone, Target Zone किंवा Stoploss Zone पैकी किमान एक पर्याय निवडा.")
    else:
        all_rows = []
        total_steps = len(sym_list) * len(selected_intervals)
        step = 0
        pbar = st.progress(0)

        for iv_label, iv_code in selected_intervals:
            for raw_s in sym_list:
                try:
                    yf_s = to_yf_ticker(raw_s)
                    raw_df = fetch_interval_data(yf_s, iv_code, scan_period_days)
                    clean_df = prepare_df(raw_df)
                    rows = scan_symbol(
                        clean_df, raw_s, iv_label, iv_code, max_base_candles,
                        lookback_candles, distance_pct_limit, selected_statuses,
                        scan_demand, scan_supply, selected_validations
                    )
                    all_rows.extend(rows)
                except Exception:
                    pass
                step += 1
                pbar.progress(min(step / max(total_steps, 1), 1.0))

        st.session_state["scan_results"] = all_rows
        st.session_state["scan_days"] = scan_period_days

if "scan_results" in st.session_state:
    results = st.session_state["scan_results"]
    days_used = st.session_state.get("scan_days", scan_period_days)

    if results:
        st.success(f"Found {len(results)} matching zones.")
        display_df = pd.DataFrame([
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in results
        ])st.write("Debug count:", len(results))
st.write(display_df)
   **Commit changes** करा आणि ॲप रीलोड झाल्यावर `Zone Data` टॅब उघडून पाहा—तिथे आकडा आणि टेबल दिसते का ते सांगा.

2. **झोन व्हॅलिडेशन आणि लेआउट नीट करण्यासाठी कोड पाठवा:**
   `app.py` मधील **झोन शोधणारे फंक्शन (`scan_symbol`)** आणि **खालचा `if "scan_results" in st.session_state:` पासून शेवटपर्यंतचा भाग** यांचा स्क्रीनशॉट किंवा कोड इथे कॉपी-पेस्ट करा.

हे दोन गोष्टी पाठवल्यावर मी तुम्हाला **एकदम तयार, व्यवस्थित इंडेंट केलेला आणि योग्य झोन व्हॅलिडेशन + चार्ट/डेटा लेआउट असलेला** कोड देतो, जेणेकरून तुम्हाला वारंवार लहान-सहान चुका दुरुस्त कराव्या लागणार नाहीत.

`Zone Data` मध्ये `Debug count` काय दिसतंय, आणि वरील कोडचा भाग पाठवाल का?
        tab_data, tab_chart = st.tabs(["📂 Zone Data", "📈 Zone Chart"])
        with tab_chart:
            if include_chart:
                options = [
                    f"{i+1}. {r['Symbol']} | {r['Interval']} | {r['Zone Type']} | {r['Zone Time']}"
                    for i, r in enumerate(results)
                ]
                chosen_idx = st.selectbox(
                    "Chart पाहण्यासाठी झोन निवडा:",
                    range(len(options)),
                    format_func=lambda idx: options[idx]
                )
                chosen_row = results[chosen_idx]
                yf_sym = to_yf_ticker(chosen_row["Symbol"])
                raw_c_df = fetch_interval_data(yf_sym, chosen_row["_iv_code"], days_used)
                clean_c_df = prepare_df(raw_c_df)
                if len(clean_c_df) > 10:
                    st.plotly_chart(build_zone_chart(clean_c_df, chosen_row), use_container_width=True)
                else:
                    st.info("या झोनसाठी चार्ट डेटा उपलब्ध नाही.")
            else:
                st.info("'Include chart' हा पर्याय बंद आहे.")
    else:
        st.info("निवडलेल्या अटींनुसार सध्या कोणताही झोन आढळला नाही.")    

                
