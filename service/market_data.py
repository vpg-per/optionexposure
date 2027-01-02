"""Live option chain: Schwab first, CBOE when Schwab is unavailable. A reading
comes wholly from one provider (chain.feed says which)."""
from __future__ import annotations

import logging

from service.gex_calculator import fetch_chain

logger = logging.getLogger(__name__)


def fetch_live_chain(ticker: str, is_index: bool | None = None):
    """(chain, reason CBOE was used or None)."""
    try:
        from service.schwab_data import fetch_schwab_chain

        return fetch_schwab_chain(ticker, is_index), None
    except (Exception, SystemExit) as e:  # noqa: BLE001
        logger.warning("%s: Schwab unavailable, using CBOE: %s", ticker, e)
        return fetch_chain(ticker=ticker, is_index=is_index, save_json=False), str(e)
