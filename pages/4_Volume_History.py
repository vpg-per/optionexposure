"""
pages/2_Volume_History.py

Second page of the GEX dashboard app. Reads spot price, call volume and put
volume snapshots for the chosen symbol from the Neon database table
(written by the main dashboard page each time it loads/refreshes a chain)
and plots:

    - Spot price      (blue line,   left y-axis)
    - Put-call ratio  (orange line, right y-axis)  = put volume / call volume

X-axis = snapshot time (Eastern). Defaults to today's market date (Eastern).
"""

import datetime as dt
from io import BytesIO

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from service.gex_calculator import (
    VOLUME_SCOPES,
    fetch_chain,
    utc_naive_to_eastern_naive,
)
from service.pcrAnalysis import (
    load_pcr_snapshots,
    pcr_change_info,
    pcr_reversal_info,
)
from service.pcrView import render_change_metrics, render_reversal_metric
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
SYNC_PRICE_THR_PCT = 0.02   # min |price change| between snapshots, in %
SYNC_PCR_THR = 0.005        # min |PCR change| between snapshots
SYNC_ALPHA = 0.18
SYNC_STYLE = {              # state -> (colour, short label, description)
    "bull":     ("#2ECC71", "In sync - bullish",  "price up, PCR down"),
    "bear":     ("#E74C3C", "In sync - bearish",  "price down, PCR up"),
    "div_up":   ("#95A5A6", "Out of sync",        "price up, PCR up"),
    "div_down": ("#8E44AD", "Out of sync",        "price down, PCR down"),
}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def sync_states(df_plot: pd.DataFrame) -> list[tuple]:
    """One (x0, x1, state) per gap between consecutive snapshots that have both a
    spot and a put-call ratio. state is None when either move is below its threshold."""
    d = df_plot.dropna(subset=["spot", "put_call_ratio"]).reset_index(drop=True)
    out = []
    for i in range(1, len(d)):
        prev_spot = float(d["spot"].iloc[i - 1])
        if not prev_spot:
            continue
        p = (float(d["spot"].iloc[i]) - prev_spot) / prev_spot * 100
        s = float(d["put_call_ratio"].iloc[i] - d["put_call_ratio"].iloc[i - 1])
        if abs(p) < SYNC_PRICE_THR_PCT or abs(s) < SYNC_PCR_THR:
            state = None
        elif p > 0 and s < 0:
            state = "bull"
        elif p < 0 and s > 0:
            state = "bear"
        elif p > 0:
            state = "div_up"
        else:
            state = "div_down"
        out.append((d["downloaded_at"].iloc[i - 1], d["downloaded_at"].iloc[i], state))
    return out


def merge_sync_bands(states: list[tuple]) -> list[tuple]:
    """Merge neighbouring gaps with the same state and drop noise, so the chart
    gets few shapes."""
    merged = []
    for x0, x1, state in states:
        if merged and merged[-1][2] == state and merged[-1][1] == x0:
            merged[-1] = (merged[-1][0], x1, state)
        else:
            merged.append((x0, x1, state))
    return [m for m in merged if m[2]]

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
fetch_live = ctl_live.checkbox("Retrieve data", value=True)
ctl_refresh.button("Refresh", type="primary", use_container_width=True)  # any click reruns the script

ticker, is_index = pick_symbol(preset_label)

scope_labels = dict(VOLUME_SCOPES)
scope = st.radio(
    "Expirations to count",
    options=[code for code, _ in VOLUME_SCOPES],
    format_func=lambda c: scope_labels[c],
    index=1,   # default to 0DTE (second option)
    horizontal=True,
)
scope_label = scope_labels[scope]

st.subheader(f"{ticker} ({scope_label}) -- Spot price & put-call ratio over time")

# --------------------------------------------------------------------------
# 1) Optionally pull + store a fresh live snapshot
# --------------------------------------------------------------------------

if fetch_live:
    with st.spinner(f"Fetching latest chain for {ticker}..."):
        try:
            chain = fetch_chain(ticker=ticker, is_index=is_index, save_json=False)
            save_snapshots(chain, source="volume_history")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not fetch/store live data: {e}")

# --------------------------------------------------------------------------
# 2) Read from the database
# --------------------------------------------------------------------------
try:
    df = load_pcr_snapshots(ticker, view_date, scope)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read from database: {e}")
    st.stop()

if df.empty:
    st.info(
        f"No {scope_label} snapshots in the database for {ticker} on {view_date}. "
        "Tick **Retrieve data** to store a snapshot now (0DTE / 1DTE / This Friday "
        "history only exists from when this feature was added)."
    )
    st.stop()

st.caption(f"{len(df)} {scope_label} snapshot(s) for {ticker} on {view_date} (read from Neon database).")

# --------------------------------------------------------------------------
# 3) Chart
# --------------------------------------------------------------------------
pcr_info = pcr_change_info(df)
pcr_rev = pcr_reversal_info(df)

# Rate of change of the put-call ratio: latest snapshot vs the one before it
# (only snapshots that have a ratio count), so it updates as new data is read.
sync_raw = sync_states(df)
sync_bands = merge_sync_bands(sync_raw)
latest_sync = sync_raw[-1][2] if sync_raw else None

m_latest, m_change, m_prev, m_rev, m_sync = st.columns(5)
render_change_metrics(pcr_info, (m_latest, m_change, m_prev))
render_reversal_metric(pcr_rev, m_rev)  # only when the latest snapshot flipped the ratio's direction
if latest_sync:
    _, sync_label, sync_desc = SYNC_STYLE[latest_sync]
    m_sync.metric("Price vs PCR (latest)", sync_label, help=sync_desc)
else:
    m_sync.metric("Price vs PCR (latest)", "Neutral",
                  help="Latest price or PCR move is below the noise threshold, or not enough snapshots.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df["downloaded_at"], y=df["spot"], name=f"{ticker} spot",
                         mode="lines+markers", line=dict(color="#2E86FF", width=2), yaxis="y1"))
fig.add_trace(go.Scatter(x=df["downloaded_at"], y=df["put_call_ratio"], name=f"Put-call ratio ({scope_label})",
                         mode="lines+markers", line=dict(color="#F39C12", width=2), yaxis="y2",
                         connectgaps=True, hovertemplate="%{y:.2f}"))

if pcr_info["label"]:
    fig.add_annotation(
        x=pcr_info["x"], y=pcr_info["y"], xref="x", yref="y2",
        text=pcr_info["label"], font=dict(color=pcr_info["color"], size=15),
        showarrow=True, arrowhead=0, arrowcolor=pcr_info["color"], ax=0, ay=-35,
    )

for x0, x1, state in sync_bands:
    fig.add_vrect(x0=x0, x1=x1, fillcolor=_rgba(SYNC_STYLE[state][0], SYNC_ALPHA),
                  line_width=0, layer="below")

fig.update_layout(
    template="plotly_dark",
    xaxis=dict(title="Market data time (Eastern time)",     tickformat="%H:%M",    hoverformat="%H:%M",),
    yaxis=dict(title=f"{ticker} spot price", side="left"),
    yaxis2=dict(title=f"Put-call ratio ({scope_label})", side="right", tickformat=".2f", overlaying="y", showgrid=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    height=560,
    margin=dict(t=60, b=40, l=60, r=60),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)
st.caption(
    "Background bands: "
    "🟩 price up + PCR down (in sync, bullish) · "
    "🟥 price down + PCR up (in sync, bearish) · "
    "⬜ price up + PCR up (out of sync, gray) · "
    "🟪 price down + PCR down (out of sync). "
    f"No band = move below noise threshold (price {SYNC_PRICE_THR_PCT}%, PCR {SYNC_PCR_THR})."
)

# --------------------------------------------------------------------------
# PNG download helper (matplotlib backend -- no browser / kaleido needed)
# --------------------------------------------------------------------------
def render_png_matplotlib(df_plot: pd.DataFrame, ticker_label: str, scope_text: str = "All dates", dpi: int = 150) -> bytes:
    matplotlib.use("Agg")
    fig_mpl, ax_price = plt.subplots(figsize=(10, 6), dpi=dpi)
    ax_vol = ax_price.twinx()

    x = df_plot["downloaded_at"]

    for x0, x1, state in merge_sync_bands(sync_states(df_plot)):
        ax_price.axvspan(x0, x1, color=SYNC_STYLE[state][0], alpha=SYNC_ALPHA, linewidth=0, zorder=0)

    ax_price.plot(x, df_plot["spot"], color="#2E86FF", linewidth=2, marker="o", label=f"{ticker_label} spot")
    pcr = df_plot["put_call_ratio"]
    ax_vol.plot(x[pcr.notna()], pcr.dropna(), color="#F39C12", linewidth=2, marker="o", label=f"Put-call ratio ({scope_text})")

    ax_price.set_xlabel("Market data time (Eastern time)")
    ax_price.set_ylabel(f"{ticker_label} spot price", color="#2E86FF")
    ax_vol.set_ylabel(f"Put-call ratio ({scope_text})")
    ax_price.set_title(f"{ticker_label} ({scope_text}) -- spot price & put-call ratio over time")

    info = pcr_change_info(df_plot)
    png_sync = sync_states(df_plot)
    png_sync_state = png_sync[-1][2] if png_sync else None
    if info["label"]:
        ax_vol.annotate(
            info["label"], xy=(info["x"], info["y"]), xytext=(0, 20), textcoords="offset points",
            ha="center", color=info["color"], fontsize=12, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=info["color"]),
        )

    ax_price.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig_mpl.autofmt_xdate()

    lines_1, labels_1 = ax_price.get_legend_handles_labels()
    lines_2, labels_2 = ax_vol.get_legend_handles_labels()
    ax_price.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

    buf = BytesIO()
    fig_mpl.tight_layout()
    # Machine-readable result embedded as PNG text chunks (read by gexProcessor).
    png_meta = {
        "PCR_STATE": info["state"],
        "PCR_DIFF": "NA" if info["diff"] is None else f"{info['diff']:+.4f}",
        "PCR_CURTIME" : "NA" if info["x"] is None else f"{info['x']}",
        "PCR_CURRENT" : "NA" if info["y"] is None else f"{info['y']}",
        "PCR_LAST" : "NA" if info["prev_y"] is None else f"{info['prev_y']}",
        "PCR_SYNC": png_sync_state or "none",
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
    file_name=f"{ticker}_{scope}_PCRHistory_{view_date.strftime('%Y%m%d')}_{eastern_now.strftime('%H%M')}.png",
    mime="image/png",
    use_container_width=True,
)

# Last 5 most recent rows as a plain-text table
recent_text = (
    f"{ticker} ({scope_label}) -- last 5 snapshots on {view_date} (Eastern time)\n\n"
    + df.tail(5)[["downloaded_at", "spot", "call_volume", "put_volume", "put_call_ratio", "source"]]
    .to_string(index=False, float_format=lambda v: f"{v:,.4f}")
    + "\n"
)
st.download_button(
    label="Download last 5 rows",
    data=recent_text,
    file_name=f"{ticker}_{scope}_last5_{view_date.strftime('%Y%m%d')}_{eastern_now.strftime('%H%M')}.txt",
    mime="text/plain",
    use_container_width=True,
)

st.caption(
    f"Showing snapshots from {view_date} (Eastern time). Put-call ratio = total put "
    "volume / total call volume, summed across the selected expirations at each snapshot time."
)

with st.expander("Raw snapshot data"):
    st.dataframe(df, use_container_width=True)
