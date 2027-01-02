"""Streamlit helpers shared by Dashboard, Volume History and Technical Bias.

    PRESETS / locate_preset / pick_symbol  - symbol selector logic (was duplicated)
    save_snapshots                         - persist one row per volume scope for a chain
"""
from __future__ import annotations

import datetime as dt
import inspect
import logging

import streamlit as st

from service.db import insert_snapshot
from service.gex_calculator import (
    CBOE_INDEX_SYMBOLS,
    EASTERN_TZ,
    atm_iv_by_scope,
    utc_naive_to_eastern_naive,
    volume_by_scope,
)

logger = logging.getLogger(__name__)

# Quote times (ET) that are stored: the options sessions, from the 7:30 early
# session to the 16:15 late close. Later stock quotes carry no new option data.
SAVE_FROM, SAVE_UNTIL = dt.time(7, 30), dt.time(16, 15, 59)


def _drop_connection_reset(record: logging.LogRecord) -> bool:
    """Hide the harmless Windows asyncio traceback (WinError 10054) logged when
    the browser drops a connection. Every other asyncio error is still logged."""
    error = record.exc_info[1] if record.exc_info else None
    return not (isinstance(error, ConnectionResetError)
                and "_call_connection_lost" in record.getMessage())


logging.getLogger("asyncio").addFilter(_drop_connection_reset)

# label -> (ticker, is_index); None = custom symbol typed by the user
PRESETS = {
    "SPY": ("SPY", False),
    "QQQ": ("QQQ", False),
    "IWM": ("IWM", False),
    "Custom symbol": None,
}
CUSTOM_LABEL = "Custom symbol"


def locate_preset(symbol: str, default: str = "SPY") -> tuple[int, str, bool]:
    """Map a (query-string) symbol to (selectbox index, custom ticker default,
    custom 'is index' default)."""
    labels = list(PRESETS)
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return labels.index(default), default, False
    for i, val in enumerate(PRESETS.values()):
        if val and val[0] == symbol:
            return i, default, False
    return labels.index(CUSTOM_LABEL), symbol, symbol in CBOE_INDEX_SYMBOLS


def pick_symbol(preset_label: str, custom_default: str = "SPY",
                custom_is_index_default: bool = False) -> tuple[str, bool]:
    """Return (ticker, is_index) for the chosen preset; for 'Custom symbol'
    renders the extra text input / checkbox row."""
    preset = PRESETS[preset_label]
    if preset is not None:
        return preset
    c_symbol, c_index = st.columns([2, 3], vertical_alignment="bottom")
    ticker = c_symbol.text_input(
        "Enter symbol (e.g. SPX, SPY, AAPL, TSLA)", value=custom_default
    ).strip().upper()
    is_index = c_index.checkbox(
        "This is a cash index (adds CBOE's leading underscore)",
        value=custom_is_index_default or ticker in CBOE_INDEX_SYMBOLS,
    )
    return ticker, is_index


def market_time_utc(chain) -> dt.datetime | None:
    """Time to store for a snapshot (naive UTC): CBOE's quote time, so charts show
    market time rather than download time.

    Returns None (skip the snapshot) when:
      - the quote time is missing or unreadable,
      - it is more than 2 minutes after the download time (which would mean it
        is not in Eastern time), or
      - it is from an earlier day (pre-market, weekend, holiday), so today's
        expiry scopes are not filed under a previous session.
    The download time is never used instead: the feed is delayed, so it would
    place the point at the wrong market time. The first two cases are logged."""
    fetched = utc_naive_to_eastern_naive(chain.as_of)
    quote = chain.quote_time
    if quote is None:
        logger.warning("%s: snapshot skipped, no readable last_trade_time (downloaded %s ET)",
                       chain.ticker, fetched.strftime("%Y-%m-%d %H:%M:%S"))
        return None
    if quote > fetched + dt.timedelta(minutes=2):
        logger.warning("%s: snapshot skipped, last_trade_time %s is ahead of download time %s ET",
                       chain.ticker, quote, fetched.strftime("%Y-%m-%d %H:%M:%S"))
        return None
    if quote.date() != fetched.date() or not SAVE_FROM <= quote.time() <= SAVE_UNTIL:
        return None
    return quote.replace(tzinfo=EASTERN_TZ).astimezone(dt.timezone.utc).replace(tzinfo=None)


def save_snapshots(chain, source: str) -> bool:
    """One DB row per scope (All / 0DTE / 1DTE / This Friday) so history builds
    up for every view. Raises on DB errors; callers decide how to report them."""
    snapshot_at = market_time_utc(chain)
    if snapshot_at is None:
        return False
    ivs = atm_iv_by_scope(chain)
    # IV is stored only once db.insert_snapshot accepts `atm_iv`.
    stores_iv = "atm_iv" in inspect.signature(insert_snapshot).parameters
    for code, (c_vol, p_vol) in volume_by_scope(chain).items():
        extra = {"atm_iv": ivs.get(code)} if stores_iv else {}
        insert_snapshot(
            symbol=chain.ticker,
            scope=code,
            snapshot_at_utc=snapshot_at,
            spot=chain.spot,
            call_volume=c_vol,
            put_volume=p_vol,
            source=source,
            feed=chain.feed,
            **extra,
        )
    return True
