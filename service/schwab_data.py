"""Option chain from Schwab market data, returned as the same ChainData as CBOE.

Sign in (needed every 7 days), from the project root:
    python -m service.schwab_data
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import sqlite3
import threading
from contextlib import closing
import numpy as np
import pandas as pd
from service.db import download_tokens
from service.alaDataManager import _get_secret
from service.gex_calculator import (
    CBOE_INDEX_SYMBOLS, CONTRACT_SIZE, ChainData, EASTERN_TZ, bs_gamma,
)

CALLBACK_URL = "https://127.0.0.1:8182"   # must match the Schwab developer portal
TOKENS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens.db")
# Expiry windows in days from today. A full SPY chain in one request can overflow.
WINDOWS = [(0, 3), (4, 10), (11, 24), (25, 45), (46, 90), (91, 200), (201, 400), (401, 1100)]
_client = None
_lock = threading.RLock()   # Streamlit sessions share the client and the token file
logger = logging.getLogger(__name__)

def _no_prompt(auth_url):
    raise RuntimeError("Schwab sign-in has expired. Run: python -m service.schwab_data")


def _issued(path: str) -> dt.datetime | None:
    """When the refresh token in a tokens file was issued, or None if unreadable."""
    if not os.path.exists(path):
        return None
    try:
        with closing(sqlite3.connect(path)) as conn:
            row = conn.execute("SELECT refresh_token_issued FROM schwabdev").fetchone()
        issued = dt.datetime.fromisoformat(row[0])
    except (sqlite3.Error, TypeError, ValueError):
        return None
    return issued if issued.tzinfo else issued.replace(tzinfo=dt.timezone.utc)


def refresh_tokens_file() -> bool:
    """Replace the local tokens file if the copy in Neon holds a newer sign-in.
    An older copy never overwrites a newer local sign-in."""
    temp = TOKENS_DB + ".new"
    try:
        download_tokens(temp)
        remote, local = _issued(temp), _issued(TOKENS_DB)
        if remote is None or (local is not None and remote <= local):
            return False
        os.replace(temp, TOKENS_DB)
        logger.info("Loaded a newer Schwab token from Neon (issued %s)", remote)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not load the Schwab token from Neon: %s", e)
        return False
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def reset_client() -> None:
    """Forget the cached client and release its hold on the tokens file."""
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:  # noqa: BLE001
            pass
        _client = None


def get_client(interactive: bool = False):
    """Only the command-line sign-in may prompt; the app fails fast instead."""
    global _client
    if _client is None or interactive:
        import schwabdev  # lazy: not needed where only CBOE is used

        key, secret = _get_secret("SCHWAB_APP_KEY"), _get_secret("SCHWAB_APP_SECRET")
        if not key or not secret:
            raise RuntimeError("SCHWAB_APP_KEY / SCHWAB_APP_SECRET not set")
        reset_client()
        if not interactive:
            refresh_tokens_file()
            if not os.path.exists(TOKENS_DB):
                _no_prompt(None)
        _client = schwabdev.Client(app_key=key, app_secret=secret, callback_url=CALLBACK_URL,
                                   tokens_db=TOKENS_DB, call_on_auth=None if interactive else _no_prompt)
    return _client


def _number(value) -> float:
    """Float, with missing values and Schwab's -999 sentinel as 0."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    return f if np.isfinite(f) and f > -999 else 0.0


def _contracts(chain: dict) -> list[dict]:
    rows = []
    for key, kind in (("callExpDateMap", "call"), ("putExpDateMap", "put")):
        for exp_key, strikes in (chain.get(key) or {}).items():
            expiry = dt.datetime.strptime(exp_key.split(":")[0], "%Y-%m-%d")
            for strike, items in strikes.items():
                for c in items:   # adjusted contracts can share a strike
                    rows.append({
                        "strike": _number(strike), "expiry": expiry, "type": kind,
                        "open_interest": int(max(0, _number(c.get("openInterest")))),
                        "volume": int(max(0, _number(c.get("totalVolume")))),
                        "iv": max(0.0, _number(c.get("volatility"))) / 100,   # Schwab sends percent
                        "gamma": max(0.0, _number(c.get("gamma"))),
                        "bid": max(0.0, _number(c.get("bid"))), "ask": max(0.0, _number(c.get("ask"))),
                    })
    return rows


def iv30_from_chain(raw: pd.DataFrame, spot: float, today: dt.date) -> float | None:
    """30-day ATM IV in percent, interpolated in total variance between expiries.
    An estimate: not CBOE's iv30 method."""
    points = []
    for expiry, group in raw[raw["iv"] > 0].groupby("expiry"):
        days = (expiry.date() - today).days
        if days >= 7:
            dist = (group["strike"] - spot).abs()
            iv = group.loc[dist == dist.min(), "iv"].mean()
            points.append((days, iv * iv * days))
    if not points or points[0][0] > 45 or points[-1][0] < 30:
        return None
    days, variance = zip(*points)
    return float(np.sqrt(np.interp(30, days, variance) / 30) * 100)


def fetch_schwab_chain(ticker: str, is_index: bool | None = None, risk_free_rate: float = 0.05) -> ChainData:
    """The chain from Schwab. After a failure, retries once if Neon has a newer token."""
    with _lock:
        try:
            return _fetch_chain(ticker, is_index, risk_free_rate)
        except Exception:
            reset_client()   # never keep a client that failed
            if not refresh_tokens_file():
                raise
            return _fetch_chain(ticker, is_index, risk_free_rate)


def _fetch_chain(ticker: str, is_index: bool | None = None, risk_free_rate: float = 0.05) -> ChainData:
    """All strikes and expiries. Raises if any window fails, so a reading is never partial."""
    client = get_client()
    name = ticker.strip().upper().lstrip("_$")
    symbol = f"${name}" if (is_index or (is_index is None and name in CBOE_INDEX_SYMBOLS)) else name
    now = dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(EASTERN_TZ).date()

    rows, spot, quote_ms, delayed = [], 0.0, 0.0, False
    for start, end in WINDOWS:
        resp = client.option_chains(symbol, contractType="ALL", includeUnderlyingQuote=True,
                                    fromDate=today + dt.timedelta(days=start),
                                    toDate=today + dt.timedelta(days=end))
        resp.raise_for_status()
        chain = resp.json()
        rows += _contracts(chain)
        under = chain.get("underlying") or {}
        spot = spot or _number(chain.get("underlyingPrice")) or _number(under.get("last"))
        quote_ms = quote_ms or _number(under.get("quoteTime")) or _number(under.get("tradeTime"))
        delayed = delayed or bool(chain.get("isDelayed"))

    raw = pd.DataFrame(rows)
    if raw.empty or spot <= 0:
        raise ValueError(f"Schwab returned no usable chain for {symbol}")

    naive_now = now.replace(tzinfo=None)
    t_years = ((raw["expiry"] - naive_now).dt.total_seconds() / (365 * 24 * 3600)).clip(lower=1 / 252 / 24)
    missing = raw["gamma"] <= 0
    if missing.any():
        raw.loc[missing, "gamma"] = [bs_gamma(spot, k, t, iv, risk_free_rate) for k, t, iv in
                                     zip(raw.loc[missing, "strike"], t_years[missing], raw.loc[missing, "iv"])]
    sign = np.where(raw["type"] == "put", -1, 1)
    raw["gex_raw"] = sign * raw["open_interest"] * raw["gamma"] * CONTRACT_SIZE * spot ** 2 * 0.01
    raw["gex_mm"] = raw["gex_raw"] / 1_000_000

    quote = (dt.datetime.fromtimestamp(quote_ms / 1000, EASTERN_TZ).replace(tzinfo=None)
             if quote_ms else None)
    return ChainData(
        ticker=name, symbol=symbol, spot=spot, as_of=naive_now, raw=raw,
        warnings=["Schwab marked this data as delayed."] if delayed else [],
        call_volume=int(raw.loc[raw["type"] == "call", "volume"].sum()),
        put_volume=int(raw.loc[raw["type"] == "put", "volume"].sum()),
        quote_time=quote, iv30=iv30_from_chain(raw, spot, today), feed="schwab")


if __name__ == "__main__":
    get_client(interactive=True).update_tokens(force_refresh_token=True)
    c = fetch_schwab_chain("SPY", False)
    print(f"spot {c.spot}  quote {c.quote_time}  calls {c.call_volume:,}  puts {c.put_volume:,}  "
          f"iv30 {c.iv30}  contracts {len(c.raw):,}  {c.warnings}")
