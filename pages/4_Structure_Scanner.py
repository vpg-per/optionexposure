"""
StructureScanner.py

Market-structure scanner (BOS / CHOCH) for LOOKUP_SYMBOL_NAMES on 4h, 1h and 15m candles.

  * 4h  = bias    -> direction of the latest 4h structure event
  * 1h  = trigger -> direction of the latest 1h structure event
  * 15m = entry   -> latest 15m structure event, classified against the 4h/1h direction:
      Continuation = 15m event in the bias direction
      Pullback     = 15m has broken against the bias (possible early reversal / pullback)
      Resumed      = a 15m CHOCH back in the bias direction after a pullback
A symbol is listed when 4h and 1h point the same way; the 15m state shows whether the lower
timeframe is confirming or turning, and can be filtered.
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

Place next to Dashboard.py (or in pages/). The structure logic lives in service/structureAnalyzer.py so other
projects (alerts etc.) can reuse it; "Download symbols" exports the alert-ready table as CSV.
"""
import datetime as dt

import pandas as pd
import streamlit as st

from service.alaDataManager import EASTERN
from service.structureAnalyzer import (
    BIAS_TF,
    ENTRY_TF,
    LOOKBACK_DAYS,
    TRIGGER_TF,
    build_signals,
    fetch_base,
    scan_symbols,
)

st.set_page_config(page_title="Structure Scanner", layout="wide")
st.title("Structure Scanner")

DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "GLD", "USD", "USO", "XLC", "XLE", "XLF", "XLK", "XLY"]
MAX_SYMBOLS = 30                      # each symbol is a separate data fetch
CACHE_TTL = 120                       # seconds

COLORS = {"Bullish": "#1a9850", "Bearish": "#d73027"}
STATE_COLORS = {"Continuation": "#dcdcdc", "Pullback": "#fbd9a8", "Resumed": "#bcdcf2"}  # light backgrounds
ARROW = {"Bullish": "\u25b2", "Bearish": "\u25bc"}


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------
if "bos_refresh_key" not in st.session_state:
    st.session_state.bos_refresh_key = 0

ctl_info, ctl_refresh = st.columns([5, 1], vertical_alignment="bottom")
symbols_text = ctl_info.text_input("Symbols (comma or space separated)", value=", ".join(DEFAULT_SYMBOLS),
                                   key="bos_symbols")
# Parse: upper-case, de-duplicate (keep order), keep only plausible ticker characters.
LOOKUP_SYMBOL_NAMES = list(dict.fromkeys(
    t for t in (x.strip().upper() for x in symbols_text.replace(",", " ").split())
    if t and all(ch.isalnum() or ch in ".-" for ch in t)))
if not LOOKUP_SYMBOL_NAMES:
    st.warning("Enter at least one symbol.")
    st.stop()
if len(LOOKUP_SYMBOL_NAMES) > MAX_SYMBOLS:
    st.warning(f"Only the first {MAX_SYMBOLS} symbols are scanned.")
    LOOKUP_SYMBOL_NAMES = LOOKUP_SYMBOL_NAMES[:MAX_SYMBOLS]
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
    """Cached 5-min bars. refresh_key only exists so the Refresh button yields a new cache entry."""
    return fetch_base(symbol, asof_iso, lookback_days)


with st.spinner(f"Fetching bars for {len(LOOKUP_SYMBOL_NAMES)} symbols and mapping 4h / 1h / 15m structure..."):
    detail, notes, errors = scan_symbols(
        LOOKUP_SYMBOL_NAMES,
        lambda sym: load_base(sym, st.session_state.bos_refresh_key, asof_iso, lookback_days))

for msg in errors:
    st.error(msg)
for msg in notes:
    st.warning(msg)
if detail.empty:
    st.stop()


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


def _state_label(sym: str, state: str) -> str:
    """State name plus an arrow for the direction of the latest 15m move."""
    d15 = entry.at[sym, "trend"]
    return f"{state} {ARROW[d15]}" if d15 in ARROW else state


# 4h and 1h must agree (15m is only calculated for those); the 15m state is informational.
signals = build_signals(detail, LOOKUP_SYMBOL_NAMES)          # alert-ready rows (also used for the download)
candidates = signals["symbol"].tolist()
states = dict(zip(signals["symbol"], signals["state_15m"]))

st.subheader("Structure")
state_filter = st.multiselect("15m state", ["Pullback", "Resumed", "Continuation"],
                              default=["Pullback", "Resumed"], key="bos_state_filter",
                              help="Pullback = 15m broke against 4h/1h. Resumed = 15m CHOCH back in the 4h/1h "
                                 "direction. Continuation = 15m moving with 4h/1h.")
aligned = [s for s in candidates if states[s] in state_filter]

if not candidates:
    st.info("No symbol has the same structure direction on 4h and 1h.")
elif not aligned:
    st.info("No 4h/1h-aligned symbol is in the selected 15m state(s)." if state_filter
            else "Select at least one 15m state.")
else:
    def _bars(sym, frame):
        v = frame.at[sym, "bars_ago"]
        return int(v) if pd.notna(v) else None

    table = pd.DataFrame({
        "4h": [_event_text(bias.at[s, "event"], bias.at[s, "trend"], bias.at[s, "event_time"]) for s in aligned],
        "1h": [_event_text(trig.at[s, "event"], trig.at[s, "trend"], trig.at[s, "event_time"]) for s in aligned],
        "15m": [_event_text(entry.at[s, "event"], entry.at[s, "trend"], entry.at[s, "event_time"]) for s in aligned],
        "15m State": [_state_label(s, states[s]) for s in aligned],
        "15m Bars Ago": [_bars(s, entry) for s in aligned],
        "Level Broken (1h)": [trig.at[s, "level"] for s in aligned],
        "Close": [trig.at[s, "close"] for s in aligned],
        "Stop Ref (1h)": [trig.at[s, "stop_ref"] for s in aligned],
    }, index=aligned)

    css = pd.DataFrame("", index=table.index, columns=table.columns)
    css["4h"] = [_color(bias.at[s, "trend"]) for s in aligned]
    css["1h"] = [_color(trig.at[s, "trend"]) for s in aligned]
    css["15m"] = [_color(entry.at[s, "trend"]) for s in aligned]
    css["15m State"] = [
        f"background-color: {STATE_COLORS.get(states[s], 'transparent')}; "
        f"color: {COLORS.get(entry.at[s, 'trend'], 'inherit')}; font-weight: 600; text-align: center"
        for s in aligned]
    styled = table.style.apply(lambda _: css, axis=None).format(
        {"Level Broken (1h)": "{:.2f}", "Close": "{:.2f}", "Stop Ref (1h)": "{:.2f}"}, na_rep="-")
    st.dataframe(styled, use_container_width=True)
    st.download_button("Download symbols", data=signals[signals["symbol"].isin(aligned)].to_csv(index=False),
                       file_name="structure_signals.csv", mime="text/csv",
                       key="bos_download")   # alert-ready CSV (see structureAnalyzer.build_signals); follows the 15m filter

as_of_txt = f"as of {asof_et:%Y-%m-%d %H:%M} ET (debug)" if asof_et is not None else "latest closed candles"
st.caption(f"Scanned {detail['symbol'].nunique()} of {len(LOOKUP_SYMBOL_NAMES)} symbols, {as_of_txt}; "
           f"{len(candidates)} aligned on 4h + 1h, {len(aligned)} shown. Each timeframe cell = latest BOS/CHOCH "
           "(green \u25b2 bullish, red \u25bc bearish) and the start time (ET) of the candle that closed beyond the "
           "level. 15m State: Pullback = 15m broke against 4h/1h, Resumed = 15m CHOCH back in the 4h/1h direction, "
           "Continuation = 15m moving with 4h/1h. Stop Ref = latest unbroken swing on the opposite side. "
           "15m is calculated only for symbols already matching on 4h and 1h; others are not listed "
           "(see the detail table below).")

# --------------------------------------------------------------------------
# Detail / debug
# --------------------------------------------------------------------------
with st.expander("Detail (all scanned symbols, latest structure per timeframe)"):
    # Rows per symbol: 15m first, then 1h, then 4h. Last Event = event + direction + candle time,
    # coloured green (bullish) / red (bearish).
    tf_order = {ENTRY_TF: 0, TRIGGER_TF: 1, BIAS_TF: 2}
    sym_order = {s: i for i, s in enumerate(LOOKUP_SYMBOL_NAMES)}
    d = detail.assign(_s=detail["symbol"].map(sym_order), _t=detail["timeframe"].map(tf_order)) \
              .sort_values(["_s", "_t"]).reset_index(drop=True)

    view = pd.DataFrame({
        "Symbol": d["symbol"],
        "Timeframe": d["timeframe"],
        "Last Event": [_event_text(e, t, ts) for e, t, ts in zip(d["event"], d["trend"], d["event_time"])],
        "Bars Ago": d["bars_ago"],
        "Level Broken": d["level"],
        "Close": d["close"],
        "Swing High": d["last_high"],
        "Swing Low": d["last_low"],
        "Stop Ref": d["stop_ref"],
    })
    css = pd.DataFrame("", index=view.index, columns=view.columns)
    css["Last Event"] = d["trend"].map(_color)
    st.dataframe(view.style.apply(lambda _: css, axis=None).format(
        {"Bars Ago": "{:.0f}", **{c: "{:.2f}" for c in ("Level Broken", "Close", "Swing High", "Swing Low", "Stop Ref")}},
        na_rep="-"), use_container_width=True, hide_index=True)
