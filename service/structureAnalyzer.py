"""structureAnalyzer.py -- market-structure (BOS / CHOCH) analysis, shared by the Streamlit
Structure Scanner page and any other project (alert runners, schedulers, notebooks).

No Streamlit dependency. Put it next to alaDataManager.py / biasCalculator.py (service/).
Credentials / data come from alaDataManager exactly as everywhere else.

Quick use from another project
------------------------------
    from service.structureAnalyzer import scan_symbols, build_signals

    detail, notes, errors = scan_symbols(["SPY", "QQQ", "GLD"])      # fetches via alaDataManager
    signals = build_signals(detail, states=("Pullback", "Resumed"))  # one row per alert candidate
    signals.to_csv("structure_signals.csv", index=False)             # or .to_dict("records") / .to_json(...)

Timeframes: 4h = bias, 1h = trigger, 15m = entry. 15m is only analysed for symbols whose 4h and
1h direction already agree.

Structure rules (closed candles only):
  * Swing high / low = pivot: the highest high / lowest low of PIVOT_BARS bars on each side.
    A swing is confirmed PIVOT_BARS bars after it forms, so it never repaints.
  * BOS   = candle CLOSE beyond the last swing in the direction of the current trend
            (continuation; also the first break when no trend is known yet).
  * CHOCH = candle CLOSE beyond the last swing AGAINST the current trend (first sign of reversal).
  * A broken swing is consumed; the next break needs a newer swing.

15m state (relative to the shared 4h/1h direction):
  Continuation = 15m event in the bias direction
  Pullback     = 15m has broken against the bias
  Resumed      = a 15m CHOCH back in the bias direction
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

try:  # package layout used by the Streamlit app
    from service.alaDataManager import fetch_stock_data, resample_bars
    from service.biasCalculator import drop_unfinished_buckets, resample_anchored
except ImportError:  # flat layout (modules side by side)
    from alaDataManager import fetch_stock_data, resample_bars
    from biasCalculator import drop_unfinished_buckets, resample_anchored

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
BIAS_TF = "4 hr"
TRIGGER_TF = "1 hr"
ENTRY_TF = "15 min"
TIMEFRAMES = [(BIAS_TF, "4h"), (TRIGGER_TF, "1h"), (ENTRY_TF, "15min")]
PIVOT_BARS = {"4 hr": 2, "1 hr": 3, "15 min": 3}   # bars on each side that define a swing high / low
MIN_BARS = 30                         # closed candles needed per timeframe
LOOKBACK_DAYS = 30                    # 5-min history fetched (enough swings on 4h)
FOUR_HOUR_ANCHOR = 1                  # 4h bars start at 01, 05, 09, 13, 17, 21 ET (local wall clock)
DIRECTIONS = ("Bullish", "Bearish")
STATES = ("Pullback", "Resumed", "Continuation")

_TF_SUFFIX = {BIAS_TF: "4h", TRIGGER_TF: "1h", ENTRY_TF: "15m"}   # column-name suffixes in build_signals


# --------------------------------------------------------------------------
# Structure engine
# --------------------------------------------------------------------------
def find_structure(df: pd.DataFrame, n: int) -> tuple[pd.DataFrame, dict]:
    """Walk closed candles oldest -> newest and return (events, state).

    events: one row per BOS/CHOCH (time, event, direction, level, close, swing_time, pos)
    state : trend (+1 / -1 / 0), last_high, last_low (latest unbroken confirmed swings)
    """
    high = df["high"].to_numpy("float64")
    low = df["low"].to_numpy("float64")
    close = df["close"].to_numpy("float64")
    idx = df.index

    trend = 0
    last_high = None   # (level, position)
    last_low = None
    events = []

    for t in range(len(df)):
        p = t - n                        # candidate pivot, confirmed now that bar t has closed
        if p >= n:
            win_h = high[p - n:p + n + 1]
            win_l = low[p - n:p + n + 1]
            if int(np.argmax(win_h)) == n:   # first max in window -> ties resolve to the earliest bar
                last_high = (high[p], p)
            if int(np.argmin(win_l)) == n:
                last_low = (low[p], p)

        c = close[t]
        if last_high is not None and c > last_high[0]:
            events.append({"time": idx[t], "event": "CHOCH" if trend == -1 else "BOS",
                           "direction": "Bullish", "level": round(last_high[0], 2),
                           "close": round(c, 2), "swing_time": idx[last_high[1]], "pos": t})
            trend, last_high = 1, None
        elif last_low is not None and c < last_low[0]:
            events.append({"time": idx[t], "event": "CHOCH" if trend == 1 else "BOS",
                           "direction": "Bearish", "level": round(last_low[0], 2),
                           "close": round(c, 2), "swing_time": idx[last_low[1]], "pos": t})
            trend, last_low = -1, None

    cols = ["time", "event", "direction", "level", "close", "swing_time", "pos"]
    state = {"trend": trend,
             "last_high": round(last_high[0], 2) if last_high else None,
             "last_low": round(last_low[0], 2) if last_low else None}
    return pd.DataFrame(events, columns=cols), state


def structure_row(symbol: str, base: pd.DataFrame, label: str, rule: str) -> tuple[dict | None, str | None]:
    """Resample 5-min `base` to one timeframe and return (summary row, skip message)."""
    base_last_end = base.index[-1] + pd.Timedelta("5min")
    if rule == "4h":
        frame = resample_anchored(base, hours=4, anchor_hour=FOUR_HOUR_ANCHOR)
    else:
        frame = resample_bars(base, rule)
    frame = drop_unfinished_buckets(frame, rule, base_last_end, wall_clock=(rule == "4h"))
    if len(frame) < MIN_BARS:
        return None, f"{symbol} {label}: only {len(frame)} closed candles (need {MIN_BARS})."

    events, state = find_structure(frame, PIVOT_BARS[label])
    row = {"symbol": symbol, "timeframe": label, "close": round(float(frame["close"].iloc[-1]), 2),
           "trend": {1: "Bullish", -1: "Bearish", 0: "None"}[state["trend"]],
           "event": None, "event_time": None, "bars_ago": None, "level": None,
           "prev_direction": None, "data_through": base_last_end,
           "last_high": state["last_high"], "last_low": state["last_low"]}
    if not events.empty:
        ev = events.iloc[-1]
        row.update(event=ev["event"], event_time=ev["time"], level=ev["level"],
                   bars_ago=len(frame) - 1 - int(ev["pos"]))
        if len(events) > 1:
            row["prev_direction"] = events.iloc[-2]["direction"]
    # Stop reference = latest unbroken swing on the opposite side of the trend.
    row["stop_ref"] = state["last_low"] if state["trend"] == 1 else (
        state["last_high"] if state["trend"] == -1 else None)
    return row, None


def entry_state(bias_direction: str, entry_trend: str, entry_event: str | None) -> str:
    """15m state relative to the shared 4h/1h direction ('-' when there is no 15m break)."""
    if entry_trend not in DIRECTIONS:
        return "-"
    if entry_trend != bias_direction:
        return "Pullback"
    return "Resumed" if entry_event == "CHOCH" else "Continuation"


# --------------------------------------------------------------------------
# Data + scan
# --------------------------------------------------------------------------
def fetch_base(symbol: str, asof_iso: str | None = None, lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Closed 5-min bars for one symbol (the only network fetch per symbol).
    asof_iso: keep only bars that had closed by then (replay). When replaying a past time,
    pass lookback_days = LOOKBACK_DAYS + days between that time and today."""
    base = fetch_stock_data(symbol, "5min", lookback_days=lookback_days)
    if asof_iso:
        base = base[base.index + pd.Timedelta("5min") <= pd.Timestamp(asof_iso)]
        if base.empty:
            raise ValueError(f"no bars closed before {asof_iso} in the fetched history")
    return base


def scan_symbols(
    symbols: Iterable[str],
    base_loader: Callable[[str], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Two-stage scan. Stage 1: 4h and 1h structure for every symbol. Stage 2: 15m structure
    only for symbols whose 4h and 1h direction agree.

    base_loader(symbol) -> 5-min bars; defaults to fetch_base (pass a cached loader to reuse data).
    Returns (detail, notes, errors): detail has one row per symbol x timeframe analysed.
    """
    loader = base_loader or fetch_base
    rows, notes, errors, bases, stage1 = [], [], [], {}, {}

    for sym in symbols:
        try:
            bases[sym] = loader(sym)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sym}: {e}")
            continue
        for label, rule in TIMEFRAMES:
            if label == ENTRY_TF:
                continue                      # 15m is only calculated for 4h/1h matches (stage 2)
            row, note = structure_row(sym, bases[sym], label, rule)
            if row:
                rows.append(row)
                stage1.setdefault(sym, {})[label] = row["trend"]
            if note:
                notes.append(note)

    entry_rule = dict(TIMEFRAMES)[ENTRY_TF]
    for sym, trends in stage1.items():
        if len(trends) == 2 and len(set(trends.values())) == 1 and next(iter(trends.values())) in DIRECTIONS:
            row, note = structure_row(sym, bases[sym], ENTRY_TF, entry_rule)
            if row:
                rows.append(row)
            if note:
                notes.append(note)

    return pd.DataFrame(rows), notes, errors


# --------------------------------------------------------------------------
# Alert-ready output
# --------------------------------------------------------------------------
def _iso(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).isoformat()


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def _stop_dist_pct(close, stop) -> float | None:
    close, stop = _num(close), _num(stop)
    return round(abs(close - stop) / close * 100, 2) if close and stop is not None else None


def build_signals(
    detail: pd.DataFrame,
    symbols: Iterable[str] | None = None,
    states: Iterable[str] | None = None,
) -> pd.DataFrame:
    """One row per symbol whose 4h and 1h direction agree, with everything an alert needs.

    symbols: keep this order / subset (default: order of appearance in `detail`).
    states : keep only these 15m states (e.g. ("Pullback", "Resumed")); default all.

    Columns: symbol, direction (shared 4h/1h), state_15m, direction_15m, close (last closed 15m
    candle), data_through_et (end of the last closed 5-min bar used), signal_key (stable id for
    de-duplicating alerts), then per timeframe 4h / 1h / 15m: event_*, time_* (start of the
    breaking candle, ET ISO-8601), bars_ago_*, level_* (level broken); plus stop_ref_1h /
    stop_ref_15m (latest unbroken opposite swing) and stop_dist_pct_1h / stop_dist_pct_15m.
    """
    columns = (["symbol", "direction", "state_15m", "direction_15m", "close", "data_through_et", "signal_key"]
               + [f"{k}_{sfx}" for sfx in ("4h", "1h", "15m") for k in ("event", "time", "bars_ago", "level")]
               + ["stop_ref_1h", "stop_dist_pct_1h", "stop_ref_15m", "stop_dist_pct_15m"])
    if detail is None or detail.empty:
        return pd.DataFrame(columns=columns)

    by_tf = {tf: detail[detail["timeframe"] == tf].set_index("symbol") for tf in _TF_SUFFIX}
    bias, trig, entry = by_tf[BIAS_TF], by_tf[TRIGGER_TF], by_tf[ENTRY_TF]
    order = list(symbols) if symbols is not None else list(dict.fromkeys(detail["symbol"]))
    wanted = set(states) if states is not None else None

    out = []
    for s in order:
        if s not in bias.index or s not in trig.index or s not in entry.index:
            continue
        direction = bias.at[s, "trend"]
        if direction not in DIRECTIONS or direction != trig.at[s, "trend"]:
            continue
        state = entry_state(direction, entry.at[s, "trend"], entry.at[s, "event"])
        if wanted is not None and state not in wanted:
            continue

        row = {"symbol": s, "direction": direction, "state_15m": state,
               "direction_15m": entry.at[s, "trend"], "close": _num(entry.at[s, "close"]),
               "data_through_et": _iso(entry.at[s, "data_through"])}
        for tf, frame in by_tf.items():
            sfx = _TF_SUFFIX[tf]
            row[f"event_{sfx}"] = frame.at[s, "event"]
            row[f"time_{sfx}"] = _iso(frame.at[s, "event_time"])
            row[f"bars_ago_{sfx}"] = None if pd.isna(frame.at[s, "bars_ago"]) else int(frame.at[s, "bars_ago"])
            row[f"level_{sfx}"] = _num(frame.at[s, "level"])
        row["stop_ref_1h"] = _num(trig.at[s, "stop_ref"])
        row["stop_dist_pct_1h"] = _stop_dist_pct(row["close"], row["stop_ref_1h"])
        row["stop_ref_15m"] = _num(entry.at[s, "stop_ref"])
        row["stop_dist_pct_15m"] = _stop_dist_pct(row["close"], row["stop_ref_15m"])
        row["signal_key"] = f"{s}|{direction}|{state}|{row['time_15m']}"
        out.append(row)

    return pd.DataFrame(out, columns=columns)
