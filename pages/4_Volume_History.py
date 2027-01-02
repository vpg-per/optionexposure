"""
pages/2_Volume_History.py

Second page of the GEX dashboard app. Reads spot price, call volume and put
volume snapshots for the chosen symbol from the Neon database table
(saved from this page when "Save snapshot" is ticked and Refresh is clicked)
and plots:

    - Spot price      (blue line,   left y-axis)
    - Put-call ratio  (orange dotted line, right y-axis)  = put volume / call volume
    - Implied vol.    (pink solid line, second right y-axis), in percent

X-axis = snapshot time (Eastern). Defaults to today's market date (Eastern).

Debug (ET): tick "Debug (ET)" and pick an as-of time (15-minute steps) to see the
page exactly as it looked at that time on the chosen market date (snapshots taken
after that time are ignored). Saving a live snapshot is disabled while debugging.
"""

import datetime as dt
from io import BytesIO

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from service.alaDataManager import EASTERN
from service.gex_calculator import (
    VOLUME_SCOPES,
    utc_naive_to_eastern_naive,
)
from service.pcrAnalysis import (
    load_pcr_snapshots,
    pcr_change_info,
)
from service.signals import (
    IV_MIN, PCR_MIN, PRICE_PCT, STYLE, bands, iv_change_info, steps,
)
from service.market_data import fetch_live_chain
from service.uiCommon import PRESETS, pick_symbol, save_snapshots

st.set_page_config(page_title="Volume", layout="wide")

# --------------------------------------------------------------------------
# Price vs put-call-ratio "sync" state (background bands on the chart)
#   price up   + PCR down -> bull     (calls leading, in sync)
#   price down + PCR up   -> bear     (puts leading, in sync)
#   price up   + PCR up   -> div_up   (out of sync: rally hedged / doubted)
#   price down + PCR down -> div_down (out of sync: selling without put demand)
#   small move on either  -> None     (noise, no band)
# --------------------------------------------------------------------------
IV_COLOR = "#FF4FD8"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# Reference table shown at the bottom of the page.
TENDENCIES_TABLE = """
| Price | IV | PCR | Band | Reading |
|---|---|---|---|---|
| Up | Down | Down | Dark green | Bullish, all in sync |
| Up | Down | Up or flat | Light green | Bullish, in sync. If PCR is up: possibly put selling or routine hedging |
| Down | Up | Up | Dark red | Bearish, all in sync |
| Down | Up | Down or flat | Light red | Bearish, in sync. If PCR is down: call chasing, or closing puts |
| Up | Up | Down | Dark amber | Rally with rising IV, calls leading. Caution: call chasing, or closing puts while expecting bigger swings |
| Up | Up | Up or flat | Light amber | Rally with rising IV, caution |
| Down | Down | Up | Dark purple | Fall with easing IV, puts leading: possibly put selling or routine hedging |
| Down | Down | Down or flat | Light purple | Quiet pullback |
| Up | Flat | Any | Gray-green | Price up, no IV signal |
| Down | Flat | Any | Gray-red | Price down, no IV signal |
"""

# --------------------------------------------------------------------------
# Controls (main page, not sidebar): these only apply to this page
# --------------------------------------------------------------------------
st.title("Volume History")

utc_now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
eastern_now = utc_naive_to_eastern_naive(utc_now)
today_eastern = eastern_now.date()

ctl_symbol, ctl_date, ctl_live, ctl_refresh = st.columns(
    [2, 2, 1, 1], vertical_alignment="bottom"
)

preset_label = ctl_symbol.selectbox("Symbol", list(PRESETS.keys()), index=0)
view_date = ctl_date.date_input("Market date (Eastern)", value=today_eastern)
fetch_live = ctl_live.checkbox("Save snapshot", value=False)
# A snapshot is saved only on the run started by this click, with the box ticked.
refresh_clicked = ctl_refresh.button("Refresh", type="primary", width="stretch")

ticker, is_index = pick_symbol(preset_label)

scope_labels = dict(VOLUME_SCOPES)
ctl_scope, ctl_debug, ctl_time = st.columns([5, 1.3, 1.7], vertical_alignment="bottom")
scope = ctl_scope.radio(
    "Expirations to count",
    options=[code for code, _ in VOLUME_SCOPES],
    format_func=lambda c: scope_labels[c],
    index=1,   # default to 0DTE (second option)
    horizontal=True,
)
scope_label = scope_labels[scope]

debug_on = ctl_debug.checkbox(
    "Debug (ET)", value=False,
    help="Show the chart and metrics as they were at a chosen time on the market date.")
asof_time = ctl_time.time_input(
    "As-of time (ET)", step=900, key="vol_asof_time_15", disabled=not debug_on,
    value=eastern_now.time().replace(minute=eastern_now.minute // 15 * 15, second=0, microsecond=0))

until = None   # None = live (all snapshots for the day)
if debug_on:
    until = pd.Timestamp(dt.datetime.combine(view_date, asof_time)).tz_localize(
        EASTERN, ambiguous=True, nonexistent="shift_forward")
    if until.tz_localize(None) >= pd.Timestamp(eastern_now):
        st.warning("As-of time is in the future; showing all snapshots instead.")
        until = None
stamp = asof_time if until is not None else eastern_now.time()

# Which lines to draw next to the spot price. Both are ticked on page load.
chk_pcr, chk_iv, _ = st.columns([1, 1, 3])
show_pcr = chk_pcr.checkbox("Put-call ratio line", value=True)
show_iv = chk_iv.checkbox("Implied volatility line", value=True)

st.subheader(f"{ticker} ({scope_label}) -- History over time")

# --------------------------------------------------------------------------
# 1) Optionally pull + store a fresh live snapshot
# --------------------------------------------------------------------------

def show_last_session(chain) -> None:
    """Figures from a chain that was not stored (market not open yet, or closed)."""
    exp = chain.raw["expiry"].dt.date
    upcoming = sorted(d for d in exp.unique() if d >= today_eastern)
    fridays = [d for d in upcoming if d.weekday() == 4]
    if scope == "ALL":
        sub, label = chain.raw, "all expiries"
    else:
        pick = (fridays if scope == "FRI" else upcoming[1:] if scope == "1DTE" else upcoming)
        if not pick:
            return
        sub, label = chain.raw[exp == pick[0]], f"expiry {pick[0]:%b %d}"
    calls = sub.loc[sub["type"] == "call", "volume"].sum()
    puts = sub.loc[sub["type"] == "put", "volume"].sum()
    quoted = sub[sub["iv"] > 0]
    dist = (quoted["strike"] - chain.spot).abs()
    iv = chain.iv30 if scope == "ALL" else (
        None if quoted.empty else quoted.loc[dist == dist.min(), "iv"].mean() * 100)
    as_of = "time unknown" if chain.quote_time is None else f"{chain.quote_time:%b %d %H:%M} ET"
    st.markdown(f"**Last session preview** ({label}, {chain.feed.upper()}, quote {as_of}). Not saved.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spot price", f"{chain.spot:.2f}")
    c2.metric("Put-call ratio", f"{puts / calls:.4f}" if calls else "n/a")
    c3.metric("IV", f"{iv:.2f}%" if iv else "n/a")
    c4.metric("Net GEX ($mm)", f"{sub['gex_mm'].sum():,.0f}")


if refresh_clicked and not debug_on:
    with st.spinner(f"Fetching latest chain for {ticker}..."):
        try:
            chain, fallback = fetch_live_chain(ticker, is_index)
            if fallback:
                st.warning(f"Schwab unavailable, used CBOE: {fallback}")
            for note in chain.warnings:
                st.caption(note)
            saved = fetch_live and save_snapshots(chain, source="volume_history")
            quote = chain.quote_time
            current = quote is not None and quote.date() == today_eastern and quote.hour * 60 + quote.minute >= 450
            if fetch_live and not saved:
                st.info("Not saved: the quote is not from today's session (7:30 to 16:15 ET) or has no usable time.")
            if not current:
                show_last_session(chain)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not fetch/store live data: {e}")

# --------------------------------------------------------------------------
# 2) Read from the database
# --------------------------------------------------------------------------
try:
    df = load_pcr_snapshots(ticker, view_date, scope, until=until)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read from database: {e}")
    st.stop()

if df.empty:
    st.info(
        f"No {scope_label} snapshots in the database for {ticker} on {view_date}"
        + (f" up to {asof_time:%H:%M} ET. " if until is not None else ". ") +
        "Tick **Save snapshot** and click **Refresh** to store one now (0DTE / 1DTE / This Friday "
        "history only exists from when this feature was added)."
    )
    st.stop()

feed_name = str(df["feed"].iloc[0]).upper() if "feed" in df else "CBOE"
st.caption(f"{len(df)} {scope_label} {feed_name} snapshot(s) for {ticker} on {view_date} (read from Neon database)."
           + (f" Debug: last snapshot shown {df['downloaded_at'].max():%H:%M} ET (cutoff {asof_time:%H:%M})." if until is not None else ""))

# IV is NaN for rows saved before it was stored (or if db.py does not return it).
df["atm_iv"] = pd.to_numeric(df["atm_iv"], errors="coerce") if "atm_iv" in df else float("nan")
has_iv = bool(df["atm_iv"].notna().any())
iv_name = "IV30" if scope == "ALL" else f"ATM IV ({scope_label})"
if show_iv and not has_iv:
    st.info("No implied volatility is stored for these snapshots, so no IV line is shown.")

# --------------------------------------------------------------------------
# 3) Chart
# --------------------------------------------------------------------------
pcr_info = pcr_change_info(df)

# Rate of change of the put-call ratio: latest snapshot vs the one before it
# (only snapshots that have a ratio count), so it updates as new data is read.
step_list = steps(df, scope)
sync_bands = bands(step_list)
latest = step_list[-1] if step_list else None

# Signal first, then the three readings behind it: price, IV and put-call ratio.
st.markdown(
    "<style>[data-testid='stMetricValue'] {font-size: 1.4rem;}</style>",
    unsafe_allow_html=True,
)
iv_info = iv_change_info(df)
m_sync, m_spot, m_iv, m_pcr = st.columns([2, 1, 1, 1])

if latest is None:
    m_sync.metric("Signal", "n/a")
    m_sync.caption("Needs at least 2 snapshots.")
elif not latest["key"]:
    m_sync.metric("Signal", "Neutral")
    m_sync.caption(f"Price moved less than {PRICE_PCT}%.")
else:
    m_sync.metric("Signal", STYLE[latest["key"]][2])

spots = df.dropna(subset=["spot"])
if spots.empty:
    m_spot.metric("Spot price", "n/a")
else:
    last = float(spots["spot"].iloc[-1])
    spot_delta, spot_help = None, f"As of {spots['downloaded_at'].iloc[-1]:%H:%M} ET."
    if len(spots) > 1:
        prev = float(spots["spot"].iloc[-2])
        spot_delta = f"{last - prev:+.2f}" + (f" ({(last - prev) / prev:+.2%})" if prev else "")
        spot_help += f" Previous {prev:.2f} at {spots['downloaded_at'].iloc[-2]:%H:%M} ET."
    m_spot.metric("Spot price", f"{last:.2f}", delta=spot_delta, help=spot_help)

iv_delta, iv_color, iv_help = None, "inverse", "No stored IV."
if iv_info["time"] is not None:
    iv_help = f"As of {iv_info['time']:%H:%M} ET."
if iv_info["diff"] is not None:
    flat = abs(iv_info["diff"]) < IV_MIN.get(scope, 0.15)
    iv_delta = f"{iv_info['diff']:+.2f} pts" + (" (flat)" if flat else "")
    iv_color = "off" if flat else "inverse"  # rising IV red, falling green
    iv_help += f" Previous {iv_info['last']:.2f}%."
m_iv.metric(f"IV ({'30-day' if scope == 'ALL' else scope_label})",
            "n/a" if iv_info["current"] is None else f"{iv_info['current']:.2f}%",
            delta=iv_delta, delta_color=iv_color, help=iv_help)

pcr_delta, pcr_color, pcr_help = None, "inverse", "No put-call ratio yet."
if pcr_info["x"] is not None:
    pcr_help = f"As of {pcr_info['x']:%H:%M} ET."
if pcr_info["diff"] is not None:
    flat = abs(pcr_info["diff"]) < PCR_MIN
    pcr_delta = f"{pcr_info['diff']:+.4f}" + (" (flat)" if flat else "")
    pcr_color = "off" if flat else "inverse"
    pcr_help += f" Previous {pcr_info['prev_y']:.4f} at {pcr_info['prev_x']:%H:%M} ET."
m_pcr.metric("Put-call ratio", "n/a" if pcr_info["y"] is None else f"{pcr_info['y']:.4f}",
             delta=pcr_delta, delta_color=pcr_color, help=pcr_help)

fig = go.Figure()
fig.add_trace(go.Scatter(x=df["downloaded_at"], y=df["spot"], name=f"{ticker} spot",
                         mode="lines+markers", line=dict(color="#2E86FF", width=2), yaxis="y1"))
if show_pcr:
    fig.add_trace(go.Scatter(x=df["downloaded_at"], y=df["put_call_ratio"], name=f"Put-call ratio ({scope_label})",
                             mode="lines+markers", line=dict(color="#F39C12", width=2, dash="dot"), yaxis="y2",
                             connectgaps=True, hovertemplate="%{y:.2f}"))

if show_iv and has_iv:
    fig.add_trace(go.Scatter(x=df["downloaded_at"], y=df["atm_iv"], name=iv_name,
                             mode="lines+markers", line=dict(color=IV_COLOR, width=2),
                             yaxis="y3", connectgaps=True, hovertemplate="%{y:.1f}%"))
    # With the ratio axis also shown, make room on the right for a third axis.
    fig.update_layout(
        xaxis=dict(domain=[0, 0.92 if show_pcr else 1.0]),
        yaxis3=dict(title=dict(text=f"{iv_name} %", font=dict(color=IV_COLOR)),
                    ticksuffix="%",
                    tickfont=dict(color=IV_COLOR), overlaying="y", side="right",
                    anchor="free", position=1.0, showgrid=False),
    )

if show_pcr and pcr_info["label"]:
    fig.add_annotation(
        x=pcr_info["x"], y=pcr_info["y"], xref="x", yref="y2",
        text=pcr_info["label"], font=dict(color=pcr_info["color"], size=15),
        showarrow=True, arrowhead=0, arrowcolor=pcr_info["color"], ax=0, ay=-35,
    )

# Bands compare price with IV, so they follow the IV checkbox.
for x0, x1, key in (sync_bands if show_iv else []):
    fig.add_vrect(x0=x0, x1=x1, fillcolor=_rgba(STYLE[key][0], STYLE[key][1]),
                  line_width=0, layer="below")

fig.update_layout(
    template="plotly_dark",
    xaxis=dict(title="Market data time (Eastern time)",     tickformat="%H:%M",    hoverformat="%H:%M",),
    yaxis=dict(title=f"{ticker} spot price", side="left"),
    yaxis2=dict(title=dict(text=f"Put-call ratio ({scope_label})", font=dict(color="#F39C12")),
                tickfont=dict(color="#F39C12"), side="right", tickformat=".2f", overlaying="y", showgrid=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    height=560,
    margin=dict(t=60, b=40, l=60, r=60),
    hovermode="x unified",
)
st.plotly_chart(fig, width="stretch")
if show_iv:
    st.caption(
        f"**Bands: colour = price and IV direction, shade = PCR confirmation. IV used: {iv_name}**  \n"
        "🟩 Price up, IV down (bullish): dark if PCR is falling, else light  \n"
        "🟥 Price down, IV up (bearish): dark if PCR is rising, else light  \n"
        "🟧 Price up, IV up (rally with rising expected risk): dark if PCR is falling, else light  \n"
        "🟪 Price down, IV down (fall with easing expected risk): dark if PCR is rising, else light  \n"
        "Gray-green / gray-red: price up / down with IV flat or unavailable  \n"
        f"No band = price moved less than {PRICE_PCT}%. "
        f"IV is flat below {IV_MIN.get(scope, 0.15)} points, "
        f"PCR below {PCR_MIN}."
    )

# --------------------------------------------------------------------------
# PNG download helper (matplotlib backend -- no browser / kaleido needed)
# --------------------------------------------------------------------------
def render_png_matplotlib(df_plot: pd.DataFrame, ticker_label: str, scope_text: str = "All dates", dpi: int = 150) -> bytes:
    matplotlib.use("Agg")
    fig_mpl, ax_price = plt.subplots(figsize=(10, 6), dpi=dpi)
    ax_vol = ax_price.twinx()

    x = df_plot["downloaded_at"]

    for x0, x1, key in (bands(steps(df_plot, scope)) if show_iv else []):
        ax_price.axvspan(x0, x1, color=STYLE[key][0], alpha=STYLE[key][1], linewidth=0, zorder=0)

    ax_price.plot(x, df_plot["spot"], color="#2E86FF", linewidth=2, marker="o", label=f"{ticker_label} spot")
    pcr = df_plot["put_call_ratio"]
    if show_pcr:
        ax_vol.plot(x[pcr.notna()], pcr.dropna(), color="#F39C12", linewidth=2, linestyle=":", marker="o",
                    label=f"Put-call ratio ({scope_text})")

    ax_price.set_xlabel("Market data time (Eastern time)")
    ax_price.set_ylabel(f"{ticker_label} spot price", color="#2E86FF")
    ax_vol.set_ylabel(f"Put-call ratio ({scope_text})", color="#F39C12")
    ax_vol.tick_params(axis="y", colors="#F39C12")
    ax_vol.set_visible(show_pcr)
    ax_price.set_title(f"{ticker_label} ({scope_text}) -- history over time")

    iv_lines, iv_labels = [], []
    if show_iv and df_plot["atm_iv"].notna().any():
        ax_iv = ax_price.twinx()
        ax_iv.spines["right"].set_position(("axes", 1.12 if show_pcr else 1.0))
        iv = df_plot["atm_iv"]
        ax_iv.plot(x[iv.notna()], iv.dropna(), color=IV_COLOR, linewidth=2, marker="o", label=iv_name)
        ax_iv.set_ylabel(f"{iv_name} %", color=IV_COLOR)
        ax_iv.tick_params(axis="y", colors=IV_COLOR)
        iv_lines, iv_labels = ax_iv.get_legend_handles_labels()

    iv_meta = iv_change_info(df_plot)  # filled even when the IV line is hidden
    info = pcr_change_info(df_plot)
    if show_pcr and info["label"]:
        ax_vol.annotate(
            info["label"], xy=(info["x"], info["y"]), xytext=(0, 20), textcoords="offset points",
            ha="center", color=info["color"], fontsize=12, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=info["color"]),
        )

    ax_price.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig_mpl.autofmt_xdate()

    lines_1, labels_1 = ax_price.get_legend_handles_labels()
    lines_2, labels_2 = ax_vol.get_legend_handles_labels()
    ax_price.legend(lines_1 + lines_2 + iv_lines, labels_1 + labels_2 + iv_labels, loc="upper left")

    buf = BytesIO()
    fig_mpl.tight_layout()
    # Machine-readable result embedded as PNG text chunks (read by gexProcessor).
    png_meta = {
        "PCR_STATE": info["state"],
        "PCR_DIFF": "NA" if info["diff"] is None else f"{info['diff']:+.4f}",
        "PCR_CURTIME" : "NA" if info["x"] is None else f"{info['x']}",
        "PCR_CURRENT" : "NA" if info["y"] is None else f"{info['y']}",
        "PCR_LAST" : "NA" if info["prev_y"] is None else f"{info['prev_y']}",
        "PCR_SYNC": (latest and latest["pcr_sync"]) or "none",
        "IV_SOURCE": scope,
        "FEED": feed_name,
        "IV_DIRECTION": "NA" if latest is None else {1: "Up", -1: "Down", 0: "Flat"}[latest["iv_dir"]],
        "PRICE_IV_STATE": STYLE[latest["key"]][2] if latest and latest["key"] else "Neutral",
        "PCR_CONFIRMS": "NA" if latest is None or not latest["key"] else ("Yes" if latest["confirms"] else "No"),
        "IV_STATE": iv_meta["state"],
        "IV_CURRENT": "NA" if iv_meta["current"] is None else f"{iv_meta['current']:.2f}",
        "IV_LAST": "NA" if iv_meta["last"] is None else f"{iv_meta['last']:.2f}",
        "IV_DIFF": "NA" if iv_meta["diff"] is None else f"{iv_meta['diff']:+.2f}",
        "IV_CURTIME": "NA" if iv_meta["time"] is None else f"{iv_meta['time']}",
    }
    fig_mpl.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", metadata=png_meta)
    plt.close(fig_mpl)
    buf.seek(0)
    return buf.getvalue()


st.divider()
png_bytes = render_png_matplotlib(df, ticker, scope_label)
st.download_button(
    label="📥 Download chart (PNG)",
    data=png_bytes,
    file_name=f"{ticker}_{scope}_PCRHistory_{view_date.strftime('%Y%m%d')}_{stamp.strftime('%H%M')}.png",
    mime="image/png",
    width="stretch",
)

# Last 5 most recent rows as a plain-text table
recent_text = (
    f"{ticker} ({scope_label}) -- last 5 snapshots on {view_date} (Eastern time)\n\n"
    + df.tail(5)[["downloaded_at", "spot", "call_volume", "put_volume", "put_call_ratio", "atm_iv", "source"]]
    .to_string(index=False, float_format=lambda v: f"{v:,.4f}")
    + "\n"
)
st.download_button(
    label="Download last 5 rows",
    data=recent_text,
    file_name=f"{ticker}_{scope}_last5_{view_date.strftime('%Y%m%d')}_{stamp.strftime('%H%M')}.txt",
    mime="text/plain",
    width="stretch",
)

st.caption(
    f"Showing snapshots from {view_date} (Eastern time). Put-call ratio = total put "
    "volume / total call volume, summed across the selected expirations at each snapshot time."
)

with st.expander("Raw snapshot data"):
    st.dataframe(df, width="stretch")

st.divider()
st.subheader("Reference: price, implied volatility and put-call ratio")
st.markdown(TENDENCIES_TABLE)
st.caption(
    "Typical tendencies, not rules. Volume doesn’t show whether options were bought or sold."
)
