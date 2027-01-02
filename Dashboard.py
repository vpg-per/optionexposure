"""
Dashboard.py

MACD trend and market structure (SMC: BOS / CHoCH) for a list of symbols on 15m, 1h and 4h
(the MACD table also shows 5m).
Bars come from service.alaDataManager (5-min bars, closed bars only); the
timeframes are resampled from them (4h bars start at 01/05/09/13/17/21 ET).
Calculation rules live in service/biasCalculator.py and service/structureAnalyzer.py.
Structure is shown for every symbol and timeframe, whether or not 4h and 1h agree.

Page order: MACD and SMC structure tables -> price levels (PDH/PDL, pre-market, opening range, ...)
-> 0DTE signal panel -> key option strikes.

Debug mode: tick "Debug: as-of time" to see the bias exactly as it would have
looked at a past Eastern date/time (only bars closed by then are used).
"""
import dataclasses
import datetime as dt
import html
import re

import pandas as pd
import altair as alt
import streamlit as st

from service.alaDataManager import EASTERN, fetch_stock_data, resample_bars
from service.levels import build_levels, levels_summary
from service.optionLevels import RANK_MODES, TOP_N, load_level_table, top_strikes
from service.pcrAnalysis import ZERO_DTE_SCOPE, load_pcr_snapshots
from service.signals import IV_MIN, PCR_MIN, STYLE, iv_change_info, steps
from service.biasCalculator import (
    MIN_BARS,
    compute_bias,
    drop_unfinished_buckets,
    latest_snapshot,
    resample_anchored,
)
from service.structureAnalyzer import LOOKBACK_DAYS, PIVOT_BARS, find_structure   # LOOKBACK_DAYS: same history as the scanner

st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Dashboard")

TIMEFRAMES = [("5 min", "5min"), ("15 min", "15min"), ("1 hr", "1h"), ("4 hr", "4h")]
TF_LABELS = [label for label, _ in TIMEFRAMES]
SMC_LABELS = [t for t in TF_LABELS if t != "5 min"]   # 5 min is for the MACD table only
FOUR_HOUR_ANCHOR = 1  # 4h bars start at 01, 05, 09, 13, 17, 21 ET (local wall clock)
CACHE_TTL = 120      # seconds
MAX_SYMBOLS = 10
OPTIONS_SYMBOL = "SPY"   # the put-call-ratio and key-strike panels are shown for this symbol only

COLORS = {"Bullish": "#1a9850",
          "Bearish": "#d73027",
          "Neutral": "#6b6b6b"}

# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------
if "bias_refresh_key" not in st.session_state:
    st.session_state.bias_refresh_key = 0

ctl_symbols, ctl_refresh = st.columns([5, 1], vertical_alignment="bottom")
raw_symbols = ctl_symbols.text_input("Symbols (comma-separated)", value="SPY, GLD, IWM, QQQ")
if ctl_refresh.button("Refresh", type="primary", use_container_width=True):
    st.session_state.bias_refresh_key += 1

now_et = dt.datetime.now(EASTERN)
ctl_debug, ctl_date, ctl_time = st.columns([2, 2, 2], vertical_alignment="bottom")
debug_on = ctl_debug.checkbox("Debug: (ET)", value=False,
                              help="Show the bias as it was at a past time instead of the latest candle.")
asof_date = ctl_date.date_input("As-of date", value=now_et.date(), max_value=now_et.date(),
                                key="bias_asof_date", disabled=not debug_on)
asof_time = ctl_time.time_input(
    "As-of time (ET)", value=now_et.time().replace(minute=now_et.minute // 5 * 5, second=0, microsecond=0),
    step=300, key="bias_asof_time", disabled=not debug_on)

asof_et = None  # None = live (latest closed candle)
if debug_on:
    asof_et = pd.Timestamp(dt.datetime.combine(asof_date, asof_time)).tz_localize(
        EASTERN, ambiguous=True, nonexistent="shift_forward")
    if asof_et >= pd.Timestamp(now_et):
        st.warning("As-of time is in the future; showing the latest closed candle instead.")
        asof_et = None

symbols = list(dict.fromkeys(s for s in re.split(r"[\s,]+", raw_symbols.upper()) if s))
if len(symbols) > MAX_SYMBOLS:
    st.warning(f"Showing the first {MAX_SYMBOLS} symbols only.")
    symbols = symbols[:MAX_SYMBOLS]
if not symbols:
    st.info("Enter at least one symbol.")
    st.stop()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_symbol_bias(symbol: str, refresh_key: int, asof_iso: str | None,
                     lookback_days: int) -> tuple[list[dict], list[str], dict | None]:
    """One 5-min fetch per symbol; every other timeframe is resampled from it.
    refresh_key only exists so the Refresh button yields a new cache entry.
    asof_iso (debug): ISO timestamp with offset; only 5-min bars that had closed
    by then are kept, so the result is the bias as it stood at that moment.
    Returns (rows, skipped-timeframe messages,
    price levels {"sr": SupportResistance, "last_close": float} or None)."""
    base = fetch_stock_data(symbol, "5min", lookback_days=lookback_days)
    if asof_iso:
        base = base[base.index + pd.Timedelta("5min") <= pd.Timestamp(asof_iso)]
        if base.empty:
            raise ValueError(f"no bars closed before {asof_iso} in the fetched history")
    base_last_end = base.index[-1] + pd.Timedelta("5min")

    rows, notes = [], []
    # Price levels (service/levels.py) from the FULL fetched history (not the 300-bar tail),
    # as of the end of the last closed bar, so debug as-of mode shows the levels of that moment.
    levels_info = None
    try:
        # Trading day = the as-of date in debug mode (not the last bar's date), so a past
        # moment only uses families whose data exists by then; live uses the last bar's date.
        level_day = pd.Timestamp(asof_iso).date() if asof_iso else base.index[-1].date()
        sr = build_levels(base, level_day, base_last_end)
        levels_info = {"sr": sr, "last_close": round(float(base["close"].iloc[-1]), 2)}
    except Exception as e:  # noqa: BLE001
        notes.append(f"{symbol} levels unavailable: {e}")
    for label, rule in TIMEFRAMES:
        if rule == "4h":
            frame = resample_anchored(base, hours=4, anchor_hour=FOUR_HOUR_ANCHOR)
        else:
            frame = resample_bars(base, rule)
        frame = drop_unfinished_buckets(frame, rule, base_last_end, wall_clock=(rule == "4h"))
        if len(frame) < MIN_BARS:
            notes.append(f"{symbol} {label}: only {len(frame)} closed bars (need {MIN_BARS}).")
            continue
        snap = latest_snapshot(compute_bias(frame))
        smc, swings = {}, {"swing_high": None, "swing_low": None}
        if label in SMC_LABELS:
            events, state = find_structure(frame, PIVOT_BARS[label])   # every BOS / CHoCH, oldest first
            swings = {"swing_high": state["last_high"], "swing_low": state["last_low"]}   # latest unbroken swings
            if not events.empty:
                last = events.iloc[-1]
                # latest direction per event type; they differ when a CHoCH has no BOS confirming it yet
                by_type = events.groupby("event")["direction"].last()
                smc = {"smc_event": last["event"], "smc_trend": last["direction"], "smc_time": last["time"],
                       "smc_color": "Neutral" if by_type.nunique() > 1 else last["direction"]}
        rows.append({"symbol": symbol, "timeframe": label, "data_through": base_last_end, **snap,
                     "smc_trend": None, "smc_event": None, "smc_time": None, "smc_color": None, **smc, **swings})
    return rows, notes, levels_info


# History must reach back LOOKBACK_DAYS before the as-of time, not just before today.
extra_days = (now_et.date() - asof_et.date()).days + 1 if asof_et is not None else 0
lookback_days = LOOKBACK_DAYS + extra_days
asof_iso = asof_et.isoformat() if asof_et is not None else None

all_rows, notes, errors, levels_by_symbol = [], [], [], {}
with st.spinner("Fetching bars and calculating bias..."):
    for sym in symbols:
        try:
            rows, skipped, lvl_info = load_symbol_bias(sym, st.session_state.bias_refresh_key,
                                                    asof_iso, lookback_days)
            levels_by_symbol[sym] = lvl_info
            all_rows.extend(rows)
            notes.extend(skipped)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sym}: {e}")

for msg in errors:
    st.error(msg)
for msg in notes:
    st.warning(msg)
if not all_rows:
    st.stop()

detail = pd.DataFrame(all_rows)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def _color(v):
    c = COLORS.get(v)
    return f"background-color: {c}; color: white; font-weight: 600; text-align: center" if c else ""


def _fmt_time(ts) -> str:
    """Bar start time as HH:MM (prefixed with the date when it isn't the reference
    day: today, or the as-of day in debug mode)."""
    ts = pd.Timestamp(ts)
    ref_day = asof_et.date() if asof_et is not None else pd.Timestamp.now(tz=ts.tz).date()
    return ts.strftime("%H:%M") if ts.date() == ref_day else ts.strftime("%m-%d %H:%M")


def _elementwise(frame: pd.DataFrame, fn) -> pd.DataFrame:
    return frame.map(fn) if hasattr(frame, "map") else frame.applymap(fn)


def _smc_label(event, trend, ts) -> str:
    """e.g. 'BOS \u25b2 13:00' (event, direction, start time of the breaking candle)."""
    if pd.isna(event) or pd.isna(ts):
        return "-"
    arrow = "\u25b2" if trend == "Bullish" else "\u25bc"
    return f"{event} {arrow} {_fmt_time(ts)}"


detail["bar_label"] = detail["bar_time"].map(_fmt_time)
detail["smc_label"] = [_smc_label(e, t, ts) for e, t, ts in
                       zip(detail["smc_event"], detail["smc_trend"], detail["smc_time"])]


def show_pivot(title: str, column: str, text_column: str = "bar_label",
               timeframes: list[str] = TF_LABELS) -> None:
    """Cell text = `text_column`; cell colour = the trend value in `column`
    (green Bullish, red Bearish, grey Neutral)."""
    idx = [s for s in symbols if s in set(detail["symbol"])]
    cols = [t for t in timeframes if t in set(detail["timeframe"])]

    def pivot(values: str) -> pd.DataFrame:
        p = detail.pivot(index="symbol", columns="timeframe", values=values).reindex(index=idx, columns=cols)
        p.index.name = None
        p.columns.name = None
        return p

    labels = pivot(text_column).fillna("-")
    css = _elementwise(pivot(column), _color)
    st.subheader(title)
    # Compact HTML table (small font and padding); scrolls sideways if the column is too narrow.
    head = "<th></th>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join(
        f"<tr><th>{html.escape(sym)}</th>"
        + "".join(f"<td style='{css.at[sym, c]}'>{html.escape(str(labels.at[sym, c]))}</td>" for c in cols)
        + "</tr>"
        for sym in idx)
    st.markdown(
        "<style>.tf-wrap{overflow-x:auto}"
        ".tf{border-collapse:collapse;font-size:0.78rem;width:auto}"
        ".tf th,.tf td{white-space:nowrap;padding:5px 8px;text-align:center;"
        "border:1px solid rgba(128,128,128,.3)}</style>"
        f"<div class='tf-wrap'><table class='tf'><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True)

col_macd, col_smc = st.columns(2)
with col_macd:
    show_pivot("macd", "macd_trend")
with col_smc:
    show_pivot("SMC structure", "smc_color", "smc_label", SMC_LABELS)
st.caption("Colour: green = Bullish, red = Bearish, grey = Neutral. Times are ET. "
           "macd: start of the last closed bar. SMC: latest BOS / CHoCH, direction, and start of the "
           "candle that closed beyond the level ('-' = no structure event). "
           "SMC grey = the latest CHoCH and BOS point in opposite directions.")


# --------------------------------------------------------------------------
# Price levels (logic: service/levels.py)
# --------------------------------------------------------------------------
def _beyond_note(summ: dict, bias: str) -> str:
    """Hint when price is above/below every named level (extension levels are already in the row)."""
    if not (summ["above_all"] or summ["below_all"]) or not summ["edge"]:
        return ""
    lbl, px = summ["edge"]
    up = summ["above_all"]
    if bias == ("Bullish" if up else "Bearish"):
        return f"{'Above' if up else 'Below'} all levels, 15m {bias.lower()}: continuation; stop ref {lbl} {px:.2f}"
    return (f"{'Above' if up else 'Below'} all levels, 15m {bias.lower()}: stretched; "
            f"watch retest of {lbl} {px:.2f}")


def _with_swings(sr, sym: str):
    """Copy of `sr` with the SMC swing highs / lows (SH / SL + timeframe) added to the named
    levels, so levels_summary ranks and merges them together with PDH, PMH, etc."""
    extra = []
    for tf, short in (("15 min", "15m"), ("1 hr", "1h"), ("4 hr", "4h")):
        row = detail[(detail["symbol"] == sym) & (detail["timeframe"] == tf)]
        for prefix, col in (("SH", "swing_high"), ("SL", "swing_low")):
            if not row.empty and pd.notna(row[col].iloc[0]):
                extra.append((f"{prefix}{short}", float(row[col].iloc[0])))
    return dataclasses.replace(sr, named=sr.named + tuple(extra))


def show_price_levels() -> None:
    st.subheader("Price levels")
    rows = []
    for sym in symbols:
        info = levels_by_symbol.get(sym)
        if not info:
            continue
        summ = levels_summary(_with_swings(info["sr"], sym), info["last_close"])
        b = detail.loc[(detail["symbol"] == sym) & (detail["timeframe"] == "15 min"), "overall_bias"]
        rows.append({"Symbol": sym, "Price": f"{info['last_close']:,.2f}", "Levels": summ["text"],
                     "Note": _beyond_note(summ, b.iloc[0] if not b.empty else "Neutral")})
    if not rows:
        st.info("No price levels available.")
        return
    table = pd.DataFrame(rows)
    if not table["Note"].any():
        table = table.drop(columns="Note")
    # One line per symbol: HTML table with nowrap cells; scrolls sideways instead of wrapping.
    head = "".join(f"<th>{html.escape(c)}</th>" for c in table.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                   for r in table.itertuples(index=False))
    st.markdown(
        "<style>.lvl-wrap{overflow-x:auto}"
        ".lvl{border-collapse:collapse;font-size:0.9rem;width:100%}"
        ".lvl th,.lvl td{white-space:nowrap;padding:4px 12px;text-align:left;"
        "border-bottom:1px solid rgba(128,128,128,.3)}"
        ".lvl th{font-weight:600}</style>"
        f"<div class='lvl-wrap'><table class='lvl'><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True)
    st.caption("SH / SL = latest unbroken SMC swing high / low on 15m, 1h or 4h. "
               "Levels within 0.03% are merged (e.g. PDH+SH1h).")
    if asof_et is not None:   # debug: say exactly which level families the as-of data supports
        avail = list(dict.fromkeys(k for s_ in symbols if levels_by_symbol.get(s_)
                                   for k in levels_by_symbol[s_]["sr"].labeled() if k != "P"))
        st.caption(f"Debug as-of {asof_et:%Y-%m-%d %H:%M} ET: only bars closed by then are used. "
                   f"Levels available: {', '.join(avail) or '-'}.")
    # st.caption("Price = last closed 5-min bar. R = resistance above, S = support below, nearest first "
    #            "(2 per side before 10:00 ET, 3 after), listed in order R1, R2, R3 | S1, S2, S3; levels within 0.03% are merged (e.g. PDL+PML). "
    #            "PDH/PDL/PDC = previous regular session; PMH/PML = pre-market (from 09:30); "
    #            "ORH/ORL = 09:30-10:00 range (from 10:00); DH/DL = day high/low incl. pre-market (from 13:00). "
    #            "Beyond all levels, R/S are topped up with PR2/PS2 (pivot R2/S2), 5DH/5DL (5-day high/low), "
    #            "ORM+/ORM- (opening-range measured move). Context only, not trade advice.")

show_price_levels()


# --------------------------------------------------------------------------
# 0DTE signal (price, IV, put-call ratio) + key strikes (SPY only; omitted when it isn't in the input field)
# Logic: service/signals.py, service/optionLevels.py
# --------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_signal_panel(symbol: str, refresh_key: int, day_iso: str, until_iso: str | None) -> dict | None:
    """Latest 0DTE signal and readings for one symbol, or None without snapshots.
    Same rules as the Volume History chart. refresh_key only busts the cache."""
    df = load_pcr_snapshots(symbol, dt.date.fromisoformat(day_iso), ZERO_DTE_SCOPE,
                            until=pd.Timestamp(until_iso) if until_iso else None)
    df = df.dropna(subset=["spot"]) if not df.empty else df
    if df.empty:
        return None
    step_list = steps(df, ZERO_DTE_SCOPE)
    latest = step_list[-1] if step_list else None
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else None
    iv = iv_change_info(df)
    return {"key": latest["key"] if latest else None,
            "signal": "n/a" if latest is None else STYLE[latest["key"]][2] if latest["key"] else "Neutral",
            "time": pd.Timestamp(last["downloaded_at"]).strftime("%H:%M"),
            "iv": iv["current"], "iv_chg": iv["diff"],
            "pcr": float(last["put_call_ratio"]) if pd.notna(last["put_call_ratio"]) else None,
            "pcr_chg": float(last["put_call_ratio"] - prev["put_call_ratio"])
                       if prev is not None else None}


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_key_levels(symbol: str, refresh_key: int) -> dict:
    """Live 0DTE strike table (volume / OI / GEX). refresh_key only busts the cache."""
    return load_level_table(symbol)


def show_signal_panel(symbol: str) -> None:
    st.subheader(f"{symbol} 0DTE signal: IV & PCR")
    day = (asof_et or pd.Timestamp(now_et)).date()
    try:
        p = load_signal_panel(symbol, st.session_state.bias_refresh_key, day.isoformat(), asof_iso)
    except Exception as e:  # noqa: BLE001
        st.warning(f"{symbol} signal: {e}")
        return
    if p is None:
        st.info(f"No 0DTE snapshots stored for {symbol} on {day}.")
        return

    def flat(value, limit):
        if value is None or pd.isna(value):
            return "-"
        return f"{value:+.4f}" if abs(value) >= limit else f"{value:+.4f} (flat)"

    row = pd.DataFrame([{
        "Signal": p["signal"],
        "Time (ET)": p["time"],
        "IV": "-" if p["iv"] is None else f"{p['iv']:.2f}%",
        "IV chg": "-" if p["iv_chg"] is None else
                  f"{p['iv_chg']:+.2f}" + (" (flat)" if abs(p["iv_chg"]) < IV_MIN[ZERO_DTE_SCOPE] else ""),
        "PCR": "-" if p["pcr"] is None else f"{p['pcr']:.4f}",
        "PCR chg": flat(p["pcr_chg"], PCR_MIN),
    }])
    css = ""
    if p["key"]:
        colour, alpha, _ = STYLE[p["key"]]
        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        css = f"background-color: rgba({r},{g},{b},{alpha + 0.15:.2f}); font-weight: 600"
    st.dataframe(row.style.map(lambda _: css, subset=["Signal"]), width="stretch", hide_index=True)


def show_key_strikes(symbol: str) -> None:
    st.subheader(f"{symbol} 0DTE key strikes (top {TOP_N} calls / puts)")
    rank_by = st.radio("Rank by", RANK_MODES, horizontal=True, key="bias_levels_rank",
                       help="Combined = 50% volume + 50% absolute GEX, each scaled to the largest strike.")
    try:
        lv = load_key_levels(symbol, st.session_state.bias_refresh_key)
    except Exception as e:  # noqa: BLE001
        st.warning(f"{symbol} option levels: {e}")
        return
    quoted = "" if lv["quote_time"] is None else f", quoted {lv['quote_time']:%b %d %H:%M} ET"
    st.caption(f"Source: {lv['feed'].upper()}{quoted}")
    if lv["fallback"]:
        st.warning(f"Schwab unavailable, showing CBOE data: {lv['fallback']}")

    # Compact diverging bar chart: calls up (green), puts down (red), spot as a dashed vertical line.
    metric = "GEX ($mm)" if rank_by == "GEX" else "Volume"
    rows, tables = [], {}
    for side, label in (("call", "Call"), ("put", "Put")):
        top = top_strikes(lv["by_strike"], lv["spot"], side, TOP_N, rank_by)
        tables[label] = top
        for r in top.to_dict("records"):
            rows.append({"Strike": float(r["Strike"]), "Side": label,
                         "Bar": abs(float(r[metric])) * (1 if side == "call" else -1),
                         "Volume": float(r["Volume"]), "OI": float(r["Open int."]),
                         "GEX": float(r["GEX ($mm)"])})
    if not rows:
        st.info("No call / put volume or GEX found.")
    else:
        chart_df, spot = pd.DataFrame(rows), float(lv["spot"])
        strikes = chart_df["Strike"].tolist() + [spot]
        pad = max(0.5, (max(strikes) - min(strikes)) * 0.08)
        xs = alt.X("Strike:Q", title=None, scale=alt.Scale(domain=[min(strikes) - pad, max(strikes) + pad], nice=False),
                   axis=alt.Axis(values=sorted(set(chart_df["Strike"])), format="~g", labelFontSize=10, grid=False))
        base = alt.Chart(chart_df).encode(x=xs)
        bars = base.mark_bar(size=18).encode(
            y=alt.Y("Bar:Q", title=metric.split(" ")[0], axis=alt.Axis(labelExpr="format(abs(datum.value), '~s')",
                                                                        labelFontSize=10, titleFontSize=10, tickCount=3)),
            color=alt.Color("Side:N", legend=None,
                            scale=alt.Scale(domain=["Call", "Put"], range=[COLORS["Bullish"], COLORS["Bearish"]])),
            tooltip=[alt.Tooltip("Strike:Q", format="~g"), "Side:N", alt.Tooltip("Volume:Q", format=",.0f"),
                     alt.Tooltip("OI:Q", title="Open int.", format=",.0f"), alt.Tooltip("GEX:Q", title="GEX ($mm)", format=",.1f")])
        spot_df = pd.DataFrame({"s": [spot]})
        rule = alt.Chart(spot_df).mark_rule(color="#f5a623", strokeDash=[4, 3], strokeWidth=2).encode(x="s:Q")
        tag = alt.Chart(spot_df).mark_text(color="#f5a623", align="left", dx=4, fontSize=11, fontWeight="bold",
                                           y=0).encode(x="s:Q", text=alt.value(f"${spot:,.2f}"))
        zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color="#888", strokeWidth=1).encode(y="z:Q")
        st.altair_chart((zero + bars + rule + tag).properties(height=140), use_container_width=True)
        

if OPTIONS_SYMBOL in symbols:
    show_signal_panel(OPTIONS_SYMBOL)
    if not debug_on:   # the option chain is always live, so it is hidden when viewing a past as-of time
        show_key_strikes(OPTIONS_SYMBOL)
