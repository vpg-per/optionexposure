"""
StructureScanner.py

Market-structure scanner (BOS / CHOCH) for LOOKUP_SYMBOL_NAMES on 4h, 1h and 15m candles.

  * 4h  = bias    -> direction of the latest 4h structure event
  * 1h  = trigger -> direction of the latest 1h structure event
  * 15m = entry   -> direction of the latest 15m structure event
A symbol is listed only when all three timeframes point the same way.
Performance: 15m structure is calculated only for symbols whose 4h and 1h structure already agree.

Structure rules (closed candles only):
  * Swing high / low = pivot: the highest high / lowest low of the PIVOT_BARS bars on each
    side. A swing is confirmed PIVOT_BARS bars after it forms, so it never repaints.
  * BOS   = candle CLOSE beyond the last swing in the direction of the current trend
            (continuation; also the first break when no trend is known yet).
  * CHOCH = candle CLOSE beyond the last swing AGAINST the current trend (first sign of reversal).
  * A broken swing is consumed; the next break needs a newer swing.

Debug mode: tick "Debug: (ET)" to see the scan as it would have looked at a past Eastern
date/time (only candles closed by then are used).

Place next to Dashboard.py (or in pages/); uses the same service/ modules.
"""
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from service.alaDataManager import EASTERN, fetch_stock_data, resample_bars
from service.biasCalculator import drop_unfinished_buckets, resample_anchored

st.set_page_config(page_title="Structure Scanner", layout="wide")
st.title("Structure Scanner (BOS / CHOCH)")

LOOKUP_SYMBOL_NAMES = ["SPY", "QQQ", "IWM", "DIA", "GLD", "USO",
                       "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLY", "XLV"]

BIAS_TF = "4 hr"
TRIGGER_TF = "1 hr"
ENTRY_TF = "15 min"
TIMEFRAMES = [(BIAS_TF, "4h"), (TRIGGER_TF, "1h"), (ENTRY_TF, "15min")]
PIVOT_BARS = {"4 hr": 2, "1 hr": 3, "15 min": 3}   # bars on each side that define a swing high / low
MIN_BARS = 30                         # closed candles needed per timeframe
LOOKBACK_DAYS = 30                    # 5-min history fetched (enough swings on 4h)
FOUR_HOUR_ANCHOR = 1                  # 4h bars start at 01, 05, 09, 13, 17, 21 ET (local wall clock)
CACHE_TTL = 120                       # seconds

COLORS = {"Bullish": "#1a9850", "Bearish": "#d73027"}
ARROW = {"Bullish": "\u25b2", "Bearish": "\u25bc"}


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


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------
if "bos_refresh_key" not in st.session_state:
    st.session_state.bos_refresh_key = 0

ctl_info, ctl_refresh = st.columns([5, 1], vertical_alignment="bottom")
ctl_info.caption("Symbols: " + ", ".join(LOOKUP_SYMBOL_NAMES))
if ctl_refresh.button("Refresh", type="primary", use_container_width=True):
    st.session_state.bos_refresh_key += 1

now_et = dt.datetime.now(EASTERN)
ctl_debug, ctl_date, ctl_time = st.columns([2, 2, 2], vertical_alignment="bottom")
debug_on = ctl_debug.checkbox("Debug: (ET)", value=False, key="bos_debug",
                              help="Show the scan as it was at a past time instead of the latest candle.")
asof_date = ctl_date.date_input("As-of date", value=now_et.date(), max_value=now_et.date(),
                                key="bos_asof_date", disabled=not debug_on)
asof_time = ctl_time.time_input(
    "As-of time (ET)", value=now_et.time().replace(minute=now_et.minute // 15 * 15, second=0, microsecond=0),
    step=900, key="bos_asof_time", disabled=not debug_on)

asof_et = None  # None = live (latest closed candle)
if debug_on:
    asof_et = pd.Timestamp(dt.datetime.combine(asof_date, asof_time)).tz_localize(
        EASTERN, ambiguous=True, nonexistent="shift_forward")
    if asof_et >= pd.Timestamp(now_et):
        st.warning("As-of time is in the future; showing the latest closed candle instead.")
        asof_et = None

# History must reach back LOOKBACK_DAYS before the as-of time, not just before today.
extra_days = (now_et.date() - asof_et.date()).days + 1 if asof_et is not None else 0
lookback_days = LOOKBACK_DAYS + extra_days
asof_iso = asof_et.isoformat() if asof_et is not None else None


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_base(symbol: str, refresh_key: int, asof_iso: str | None, lookback_days: int) -> pd.DataFrame:
    """Closed 5-min bars for one symbol (the only network fetch per symbol).
    refresh_key only exists so the Refresh button yields a new cache entry.
    asof_iso (debug): only 5-min bars that had closed by then are kept."""
    base = fetch_stock_data(symbol, "5min", lookback_days=lookback_days)
    if asof_iso:
        base = base[base.index + pd.Timedelta("5min") <= pd.Timestamp(asof_iso)]
        if base.empty:
            raise ValueError(f"no bars closed before {asof_iso} in the fetched history")
    return base


def structure_row(symbol: str, base: pd.DataFrame, label: str, rule: str) -> tuple[dict | None, str | None]:
    """Resample `base` to one timeframe and return (summary row, skip message)."""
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
           "last_high": state["last_high"], "last_low": state["last_low"]}
    if not events.empty:
        ev = events.iloc[-1]
        row.update(event=ev["event"], event_time=ev["time"], level=ev["level"],
                   bars_ago=len(frame) - 1 - int(ev["pos"]))
    # Stop reference = latest unbroken swing on the opposite side of the trend.
    row["stop_ref"] = state["last_low"] if state["trend"] == 1 else (
        state["last_high"] if state["trend"] == -1 else None)
    return row, None


all_rows, notes, errors, bases = [], [], [], {}
stage1_trends = {}   # symbol -> {timeframe: trend}
with st.spinner(f"Fetching bars for {len(LOOKUP_SYMBOL_NAMES)} symbols and mapping 4h / 1h structure..."):
    for sym in LOOKUP_SYMBOL_NAMES:
        try:
            bases[sym] = load_base(sym, st.session_state.bos_refresh_key, asof_iso, lookback_days)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sym}: {e}")
            continue
        for label, rule in TIMEFRAMES:
            if label == ENTRY_TF:
                continue                      # 15m is only calculated for 4h/1h matches (below)
            row, note = structure_row(sym, bases[sym], label, rule)
            if row:
                all_rows.append(row)
                stage1_trends.setdefault(sym, {})[label] = row["trend"]
            if note:
                notes.append(note)

# Stage 2: 15m BOS/CHOCH only for symbols whose 4h and 1h structure already agree.
stage2 = [s for s in LOOKUP_SYMBOL_NAMES
          if len(stage1_trends.get(s, {})) == 2
          and len(set(stage1_trends[s].values())) == 1
          and next(iter(stage1_trends[s].values())) in ARROW]
entry_rule = dict(TIMEFRAMES)[ENTRY_TF]
for sym in stage2:
    row, note = structure_row(sym, bases[sym], ENTRY_TF, entry_rule)
    if row:
        all_rows.append(row)
    if note:
        notes.append(note)

for msg in errors:
    st.error(msg)
for msg in notes:
    st.warning(msg)
if not all_rows:
    st.stop()

detail = pd.DataFrame(all_rows)



# --------------------------------------------------------------------------
# Aligned table: 4h bias == 1h trigger
# --------------------------------------------------------------------------
def _color(v):
    c = COLORS.get(v)
    return f"background-color: {c}; color: white; font-weight: 600; text-align: center" if c else ""


def _fmt_time(ts) -> str:
    """Bar start as HH:MM, prefixed with the date when it isn't the reference day."""
    if ts is None or pd.isna(ts):
        return "-"
    ts = pd.Timestamp(ts)
    ref_day = asof_et.date() if asof_et is not None else pd.Timestamp.now(tz=ts.tz).date()
    return ts.strftime("%H:%M") if ts.date() == ref_day else ts.strftime("%m-%d %H:%M")


def _event_text(event, direction, ts=None) -> str:
    """e.g. 'BOS \u25b2 13:00' (event, direction arrow, candle start time)."""
    if not event or direction not in ARROW:
        return "-"
    return f"{event} {ARROW[direction]} {_fmt_time(ts)}" if ts is not None else f"{event} {ARROW[direction]}"


bias = detail[detail["timeframe"] == BIAS_TF].set_index("symbol")
trig = detail[detail["timeframe"] == TRIGGER_TF].set_index("symbol")
entry = detail[detail["timeframe"] == ENTRY_TF].set_index("symbol")

aligned = []
for s in LOOKUP_SYMBOL_NAMES:
    if s in bias.index and s in trig.index and s in entry.index:
        trends = {bias.at[s, "trend"], trig.at[s, "trend"], entry.at[s, "trend"]}
        if len(trends) == 1 and next(iter(trends)) in ARROW:
            aligned.append(s)

st.subheader("Structure aligned: 4h, 1h and 15m")
if not aligned:
    st.info("No symbol has the same structure direction on 4h, 1h and 15m.")
else:
    table = pd.DataFrame({
        "4h": [_event_text(bias.at[s, "event"], bias.at[s, "trend"], bias.at[s, "event_time"]) for s in aligned],
        "1h": [_event_text(trig.at[s, "event"], trig.at[s, "trend"], trig.at[s, "event_time"]) for s in aligned],
        "15m": [_event_text(entry.at[s, "event"], entry.at[s, "trend"], entry.at[s, "event_time"]) for s in aligned],
        "1h Bars Ago": [int(trig.at[s, "bars_ago"]) for s in aligned],
        "Level Broken (1h)": [trig.at[s, "level"] for s in aligned],
        "Close": [trig.at[s, "close"] for s in aligned],
        "Stop Ref (1h)": [trig.at[s, "stop_ref"] for s in aligned],
    }, index=aligned)

    css = pd.DataFrame("", index=table.index, columns=table.columns)
    css["4h"] = [_color(bias.at[s, "trend"]) for s in aligned]
    css["1h"] = [_color(trig.at[s, "trend"]) for s in aligned]
    css["15m"] = [_color(entry.at[s, "trend"]) for s in aligned]
    styled = table.style.apply(lambda _: css, axis=None).format(
        {"Level Broken (1h)": "{:.2f}", "Close": "{:.2f}", "Stop Ref (1h)": "{:.2f}"}, na_rep="-")
    st.dataframe(styled, use_container_width=True)
    st.download_button("Download symbols", data="\n".join(f"{s},{bias.at[s, 'trend']}" for s in aligned),
                       file_name="structure_symbols.txt", mime="text/plain",
                       key="bos_download")   # one per line, e.g. "SPY,Bullish"

as_of_txt = f"as of {asof_et:%Y-%m-%d %H:%M} ET (debug)" if asof_et is not None else "latest closed candles"
st.caption(f"Scanned {detail['symbol'].nunique()} of {len(LOOKUP_SYMBOL_NAMES)} symbols, {as_of_txt}; "
           f"{len(aligned)} aligned. Each timeframe cell = latest BOS/CHOCH (green \u25b2 bullish, red \u25bc bearish) and the start time (ET) of the "
           "candle that closed beyond the level; Stop Ref = latest unbroken "
           "swing on the opposite side. 15m is calculated only for symbols already matching on 4h and 1h. "
           "Symbols with no structure break or with timeframes disagreeing "
           "are not listed (see the detail table below).")

# --------------------------------------------------------------------------
# Detail / debug
# --------------------------------------------------------------------------
with st.expander("Detail (all scanned symbols, latest structure per timeframe)"):
    view = detail.copy()
    view["event_time"] = view["event_time"].map(_fmt_time)
    view["event"] = [(_event_text(e, d) if e else "-") for e, d in zip(view["event"], view["trend"])]
    view = view[["symbol", "timeframe", "trend", "event", "event_time", "bars_ago", "level",
                 "close", "last_high", "last_low", "stop_ref"]]
    view.columns = ["Symbol", "Timeframe", "Trend", "Last Event", "Bar start (ET)", "Bars Ago",
                    "Level Broken", "Close", "Swing High", "Swing Low", "Stop Ref"]
    sym_order = {s: i for i, s in enumerate(LOOKUP_SYMBOL_NAMES)}
    tf_order = {BIAS_TF: 0, TRIGGER_TF: 1, ENTRY_TF: 2}
    view = view.sort_values(["Symbol", "Timeframe"],
                            key=lambda s: s.map(sym_order if s.name == "Symbol" else tf_order))
    st.dataframe(view.style.map(_color, subset=["Trend"]).format(
        {c: "{:.2f}" for c in ("Level Broken", "Close", "Swing High", "Swing Low", "Stop Ref")}, na_rep="-"),
        use_container_width=True, hide_index=True)
