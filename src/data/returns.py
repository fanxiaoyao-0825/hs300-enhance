"""Future returns for offline factor tests and event studies only.

These outputs contain future information and must not be used directly as
trading signals. See get_holding_periods() for the earliest availability.
"""

import numpy as np
import pandas as pd

from . import loader


def get_holding_periods() -> pd.DataFrame:
    """Return entry, exit and IC maturity for each rebalance date.

    All dates come from the trading calendar. Entry is the next session's
    open; exit and availability are the open after the next rebalance.
    The confirmed mature_date is the exit-open price availability date.
    Calendar dates assume the exit price is available at that open. If it
    arrives later, downstream must use its actual availability date instead.
    Missing future dates remain NaT. The availability time is the open.
    """
    calendar = loader.get_calendar()
    if calendar.empty:
        empty_dates = pd.DatetimeIndex([], name="date")
        return pd.DataFrame(
            {
                "entry_date": pd.Series(index=empty_dates, dtype="datetime64[ns]"),
                "exit_date": pd.Series(index=empty_dates, dtype="datetime64[ns]"),
                "available_date": pd.Series(index=empty_dates, dtype="datetime64[ns]"),
                "mature_date": pd.Series(index=empty_dates, dtype="datetime64[ns]"),
                "available_at": pd.Series(index=empty_dates, dtype="object"),
            }
        )

    rebalance = loader.get_rebalance_dates(calendar[0], calendar[-1])
    next_session = pd.Series(calendar, index=calendar).shift(-1)
    entry_dates = next_session.reindex(rebalance)
    exit_dates = entry_dates.shift(-1)
    periods = pd.DataFrame(
        {
            "entry_date": entry_dates,
            "exit_date": exit_dates,
            "available_date": exit_dates,
            "mature_date": exit_dates,
        },
        index=rebalance,
    )
    periods["available_at"] = "open"
    periods.loc[periods["available_date"].isna(), "available_at"] = None
    return periods


def _valid_price(price: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Mask zero, negative, missing and non-finite prices."""
    return price.where(np.isfinite(price) & price.gt(0))


def get_holding_returns() -> pd.DataFrame:
    """Return rebalance-date-by-stock holding-period returns.

    Prices are adjusted opens at the next sessions after consecutive
    rebalance dates. Incomplete periods or invalid prices yield NaN.
    The matching dates and earliest availability are in get_holding_periods().
    """
    calendar = loader.get_calendar()
    prices = _valid_price(loader.get_panel("open_adj").reindex(calendar))
    periods = get_holding_periods()

    entry_prices = prices.reindex(pd.DatetimeIndex(periods["entry_date"]))
    exit_prices = prices.reindex(pd.DatetimeIndex(periods["exit_date"]))
    entry_prices.index = periods.index
    exit_prices.index = periods.index
    returns = exit_prices.div(entry_prices).sub(1)
    return returns.where(np.isfinite(returns))


def get_forward_excess(horizon: int) -> pd.DataFrame:
    """Return event-date-by-stock excess returns for 5 or 20 sessions.

    The entry is the session after the event at open. The confirmed end is
    the horizon-th session after the event at close.
    The same open-to-close window is used for the HS300 price index.
    Invalid endpoint prices or an incomplete window produce NaN.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon not in (5, 20):
        raise ValueError("horizon must be 5 or 20 trading sessions")

    calendar = loader.get_calendar()
    stock_open = _valid_price(loader.get_panel("open_adj").reindex(calendar))
    stock_close = _valid_price(loader.get_panel("close_adj").reindex(calendar))
    index_open = _valid_price(loader.get_index("hs300_open").reindex(calendar))
    index_close = _valid_price(loader.get_index("hs300_close").reindex(calendar))

    stock_returns = stock_close.shift(-horizon).div(stock_open.shift(-1)).sub(1)
    index_returns = index_close.shift(-horizon).div(index_open.shift(-1)).sub(1)
    excess = stock_returns.sub(index_returns, axis="index")
    return excess.where(np.isfinite(excess))
