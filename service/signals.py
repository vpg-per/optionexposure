"""Background-band logic for the Volume History page (place in service/).

Colour = price and IV direction. Shade = whether the put-call ratio confirms
the price move. IV is that of the selected expiration scope.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Smallest change between two snapshots that counts: price in %, PCR in ratio
# units, IV in points by scope. Starting values, set for readings about 15 minutes
# apart: refine as more data is collected.
PRICE_PCT = 0.04
PCR_MIN = 0.01
IV_MIN = {"0DTE": 0.30, "1DTE": 0.15, "FRI": 0.15, "ALL": 0.05}
# 0DTE IV is erratic at the open and collapses at expiry: ignore those readings.
ZERO_DTE_FROM, ZERO_DTE_UNTIL = "09:45", "16:00"
# No price, PCR or IV signal from readings before this time (all scopes).
SIGNALS_FROM = "09:45"

# (price direction, IV direction, PCR confirms) -> (colour, opacity, label)
STYLE = {
    (1, -1, True): ("#2ECC71", .40, "Bullish, all in sync"),
    (1, -1, False): ("#2ECC71", .16, "Bullish, in sync"),
    (-1, 1, True): ("#E74C3C", .40, "Bearish, all in sync"),
    (-1, 1, False): ("#E74C3C", .16, "Bearish, in sync"),
    (1, 1, True): ("#F39C12", .40, "Rally, IV up, calls leading"),
    (1, 1, False): ("#F39C12", .16, "Rally, IV up, caution"),
    (-1, -1, True): ("#8E44AD", .45, "Fall, IV easing, puts leading"),
    (-1, -1, False): ("#8E44AD", .18, "Quiet pullback"),
}
# No IV signal (flat or missing): one shade whatever the ratio does.
for _confirms in (True, False):
    STYLE[(1, 0, _confirms)] = ("#6B9E7E", .22, "Price up, no IV signal")
    STYLE[(-1, 0, _confirms)] = ("#A8716F", .22, "Price down, no IV signal")


def steps(df: pd.DataFrame, scope: str) -> list[dict]:
    """One dict per gap between snapshots. `key` is a STYLE key, or None when the
    price move is below its threshold."""
    d = df.dropna(subset=["spot"])
    d = d[d["downloaded_at"].dt.strftime("%H:%M") >= SIGNALS_FROM].reset_index(drop=True)
    iv = pd.to_numeric(d["atm_iv"], errors="coerce") if "atm_iv" in d else pd.Series(np.nan, index=d.index)
    if scope == "0DTE":
        hhmm = d["downloaded_at"].dt.strftime("%H:%M")
        iv = iv.where((hhmm >= ZERO_DTE_FROM) & (hhmm < ZERO_DTE_UNTIL))
    out = []
    for i in range(1, len(d)):
        a, b = d.iloc[i - 1], d.iloc[i]
        if not a["spot"]:
            continue
        price_pct = (b["spot"] - a["spot"]) / a["spot"] * 100
        pcr = b["put_call_ratio"] - a["put_call_ratio"]
        change = iv.iloc[i] - iv.iloc[i - 1]
        iv_dir = 0 if pd.isna(change) or abs(change) < IV_MIN.get(scope, 0.15) else int(np.sign(change))
        price_dir = 0 if abs(price_pct) < PRICE_PCT else int(np.sign(price_pct))
        pcr_dir = 0 if pd.isna(pcr) or abs(pcr) < PCR_MIN else int(np.sign(pcr))
        confirms = price_dir != 0 and pcr_dir == -price_dir
        sync = None  # price vs ratio only, kept for the PCR_SYNC metadata
        if price_dir and pcr_dir:
            sync = (("bull" if pcr_dir < 0 else "div_up") if price_dir > 0
                    else ("bear" if pcr_dir > 0 else "div_down"))
        out.append({"x0": a["downloaded_at"], "x1": b["downloaded_at"],
                    "key": (price_dir, iv_dir, confirms) if price_dir else None,
                    "iv_dir": iv_dir, "confirms": confirms, "pcr_sync": sync})
    return out


def bands(step_list: list[dict]) -> list[tuple]:
    """(x0, x1, style key), neighbours with the same key merged, noise dropped."""
    merged = []
    for s in step_list:
        key = s["key"]
        if merged and merged[-1][2] == key and merged[-1][1] == s["x0"]:
            merged[-1] = (merged[-1][0], s["x1"], key)
        else:
            merged.append((s["x0"], s["x1"], key))
    return [m for m in merged if m[2]]


def iv_change_info(df_plot: pd.DataFrame) -> dict:
    """Change in implied volatility (percentage points) between the last two
    snapshots that have an IV. Used by the metric and the PNG metadata."""
    valid = df_plot.dropna(subset=["atm_iv"])
    info = {"state": "unavailable", "diff": None, "current": None, "last": None, "time": None}
    if valid.empty:
        return info
    info["current"] = float(valid["atm_iv"].iloc[-1])
    info["time"] = valid["downloaded_at"].iloc[-1]
    if len(valid) < 2:
        return info
    info["last"] = float(valid["atm_iv"].iloc[-2])
    diff = round(info["current"] - info["last"], 2)
    info["diff"] = diff
    info["state"] = "Up" if diff > 0 else "Down" if diff < 0 else "No change"
    return info
