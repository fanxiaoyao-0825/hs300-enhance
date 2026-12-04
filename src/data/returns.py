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
    rebalance dates. Incomplete periods, invalid prices and suspended or
    unknown-status endpoints yield NaN.
    The matching dates and earliest availability are in get_holding_periods().
    """
    calendar = loader.get_calendar()
    prices = _valid_price(loader.get_panel("open_adj").reindex(calendar))
    status = loader.get_panel("tradestatus").reindex(index=calendar, columns=prices.columns)
    prices = prices.where(status.eq(1))
    periods = get_holding_periods()

    entry_prices = prices.reindex(pd.DatetimeIndex(periods["entry_date"]))
    exit_prices = prices.reindex(pd.DatetimeIndex(periods["exit_date"]))
    entry_prices.index = periods.index
    exit_prices.index = periods.index
    returns = exit_prices.div(entry_prices).sub(1)
    return returns.where(np.isfinite(returns))


def get_forward_excess(horizon: int, *, return_reasons: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """R2 excess return, event t+1 open to t+N+1 open; N is 5 or 20.

    By default return the original DataFrame. Pass return_reasons=True to
    receive (returns, reasons) and retain the R2 missing-value reasons.
    """
    values, reasons = _get_forward_excess_details(horizon)
    return (values, reasons) if return_reasons else values


def _get_forward_excess_details(horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (excess, reasons), both event-date by stock.

    The empty string means a valid result. Otherwise the corresponding NaN
    has one or more semicolon-separated reasons. A missing/unknown endpoint
    tradestatus is not treated as tradable. Consumers must save or report
    the reasons when using these evaluation labels (R2).
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon not in (5, 20):
        raise ValueError("horizon must be 5 or 20 trading sessions")

    calendar = loader.get_calendar()
    stock_open = _valid_price(loader.get_panel("open_adj").reindex(calendar))
    status = loader.get_panel("tradestatus").reindex(index=calendar, columns=stock_open.columns)
    index_open = _valid_price(loader.get_index("hs300_open").reindex(calendar))
    entry, exit_ = stock_open.shift(-1), stock_open.shift(-(horizon + 1))
    status_entry, status_exit = status.shift(-1), status.shift(-(horizon + 1))
    index_entry, index_exit = index_open.shift(-1), index_open.shift(-(horizon + 1))
    available = pd.Series(np.arange(len(calendar)), index=calendar).add(horizon + 1).lt(len(calendar))
    reasons = pd.DataFrame('', index=calendar, columns=stock_open.columns, dtype=object)

    def add(mask: pd.DataFrame, label: str) -> None:
        nonlocal reasons
        reasons = reasons.mask(mask, reasons + label + ';')

    complete = pd.DataFrame(np.repeat(available.to_numpy()[:, None], len(stock_open.columns), axis=1), index=calendar, columns=stock_open.columns)
    add(~complete, 'incomplete_calendar')
    add(complete & entry.isna(), 'missing_stock_entry_open')
    add(complete & exit_.isna(), 'missing_stock_exit_open')
    add(complete & status_entry.eq(0), 'suspended_entry')
    add(complete & status_exit.eq(0), 'suspended_exit')
    add(complete & ~status_entry.isin([0, 1]), 'unknown_entry_status')
    add(complete & ~status_exit.isin([0, 1]), 'unknown_exit_status')
    bad_index = index_entry.isna() | index_exit.isna()
    bad_index_frame = pd.DataFrame(np.repeat(bad_index.to_numpy()[:, None], len(stock_open.columns), axis=1), index=calendar, columns=stock_open.columns)
    add(complete & bad_index_frame, 'missing_index_open')
    reasons = reasons.apply(lambda col: col.str.rstrip(';'))
    stock_returns = exit_.div(entry).sub(1)
    index_returns = index_exit.div(index_entry).sub(1)
    excess = stock_returns.sub(index_returns, axis="index")
    return excess.where(reasons.eq('') & np.isfinite(excess)), reasons
