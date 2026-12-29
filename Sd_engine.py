        # CMP पासून झोनचे अंतर (ON/OFF चेकबॉक्सवर अवलंबून)
        dist_pct = abs(cmp_price - proximal) / max(cmp_price, 1e-9) * 100.0
        if use_dist_filter and dist_pct > float(dist_limit_pct):
            failed.append("Dist")
        if failed:
            continue

        # जुने व नवीन दोन्ही Untested झोन साठवण्यासाठी वय (bars / days)
        age_bars = int((len(df) - 1) - (i + 2))
        ts = df.index[i + 2]
        age_days = int(max(0, (df.index[-1] - ts).total_seconds() // 86400))
        zone_era = "Old/Deep" if age_days >= 30 else "Recent"
        time_str = ts.strftime("%Y-%m-%d IST") if tf == "1d" else ts.strftime("%Y-%m-%d %H:%M IST")

        zones.append({
            "Grade": grade, "Symbol": symbol, "TF": tf, "Fresh": "Untested",
            "Era": zone_era, "AgeDays": age_days, "AgeBars": age_bars,
            "BaseCandles": base_candles, "LegOuts": legout_count,
            "Type": ztype, "Pattern": pattern, "VolRatio": round(vol_ratio, 2),
            "TRRatio": round(tr_ratio, 2), "RR": round(rr, 2),
            "Entry": round(proximal, 2), "Distal": round(distal, 2),
            "CMP": round(cmp_price, 2), "Dist %": round(dist_pct, 2),
            "leg_in_pos": i, "base_start_pos": i + 1, "leg_out_pos": i + 2,
            "formed_time": time_str,
        })

    # CMP च्या जवळचे आणि ताकदवान (नवीन + जुने दोन्ही Untested) झोन वर
    return sorted(
        zones,
        key=lambda x: (
            x["Grade"] != "A+",
            x["Dist %"] if use_dist_filter else 0.0,
            -x["VolRatio"],
            -x["RR"],
        ),
    )
