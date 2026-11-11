"""Read the local Parquet tables defined in the data handoff.

The eight readers share one directory. Use use_data_dir() to switch from
data/processed to another local dataset for a run.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR: ContextVar[Path] = ContextVar("hs300_data_dir", default=ROOT / "data/processed")


@contextmanager
def use_data_dir(data_dir: str | Path) -> Iterator[None]:
    """Temporarily use an absolute path or one relative to the project root."""
    path = Path(data_dir)
    token = _DATA_DIR.set(path if path.is_absolute() else ROOT / path)
    try:
        yield
    finally:
        _DATA_DIR.reset(token)


def _read(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = _DATA_DIR.get() / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} table: {path}")
    frame = pd.read_parquet(path, columns=columns)
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def get_calendar() -> pd.DatetimeIndex:
    """Return calendar.parquet sessions as an ascending date index."""
    dates = _read("calendar", ["date"])["date"]
    return pd.DatetimeIndex(dates, name="date").sort_values()


def get_rebalance_dates(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return month-end trading sessions within the inclusive start/end bounds.

    Find month ends on the full calendar first, so a mid-month end bound
    does not turn the last date of a partial slice into a rebalance date.
    """
    calendar = get_calendar()
    month_ends = calendar[~calendar.to_period("M").duplicated(keep="last")]
    return month_ends[(month_ends >= pd.Timestamp(start)) & (month_ends <= pd.Timestamp(end))]


def get_panel(
    field: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    codes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return one daily value field as a date-by-code DataFrame.

    Bounds are inclusive when supplied. Requested codes retain their order,
    with missing observations left as missing values.
    """
    if field in {"date", "code"}:
        raise ValueError("field must be a daily value column")
    frame = _read("daily", ["date", "code", field])
    if start is not None:
        frame = frame.loc[frame["date"].ge(pd.Timestamp(start))]
    if end is not None:
        frame = frame.loc[frame["date"].le(pd.Timestamp(end))]
    if codes is not None:
        frame = frame.loc[frame["code"].isin(codes)]
    panel = frame.pivot(index="date", columns="code", values=field).sort_index()
    return panel if codes is None else panel.reindex(columns=list(codes))


def _codes(name: str, date: pd.Timestamp) -> list[str]:
    frame = _read(name, ["date", "code"])
    selected = frame.loc[frame["date"].eq(date), "code"]
    if name == "hs300_members" and selected.empty:
        raise KeyError(f"No verified membership snapshot for {date.date()}")
    return selected.tolist()


def get_universe(date: str | pd.Timestamp) -> list[str]:
    """Return the eligible codes from universe.parquet on a rebalance date.

    Raise ValueError on other dates and KeyError for missing membership or
    an incomplete month in the local sample's coverage manifest.
    """
    day = pd.Timestamp(date)
    if day not in get_rebalance_dates(day, day):
        raise ValueError(f"Not a rebalance date: {day.date()}")
    # An empty but valid universe is distinguishable from a missing snapshot.
    members = get_members(day)
    manifest = _DATA_DIR.get() / "coverage.json"
    if manifest.is_file():
        coverage = json.loads(manifest.read_text(encoding="utf-8"))
        if coverage.get("release") == "real_sample":
            known = coverage["known_universe_rows_by_month"].get(day.date().isoformat(), 0)
            if known != len(members):
                raise KeyError(f"Incomplete universe for {day.date()}: {known}/{len(members)} verified")
    return _codes("universe", day)


def get_members(date: str | pd.Timestamp) -> list[str]:
    """Return the unfiltered constituent codes for the exact snapshot date.

    Raise KeyError when no snapshot exists for that date.
    """
    return _codes("hs300_members", pd.Timestamp(date))


def get_index(
    field: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Return one index or benchmark field as a date-sorted Series.

    Use start/end for inclusive date bounds. The bench_source field holds
    source labels instead of numbers.
    """
    frame = _read("index")
    if "date" in frame:
        frame = frame.set_index("date")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
    return frame.sort_index().loc[start:end, field]


def get_tradable(date: str | pd.Timestamp) -> pd.DataFrame:
    """Return one date's suspended and open limit flags, indexed by code."""
    frame = _read("tradable")
    return frame.loc[frame["date"].eq(pd.Timestamp(date))].set_index("code").drop(columns="date")


def get_industry(date: str | pd.Timestamp) -> pd.Series | None:
    """Return one date's industry labels indexed by code.

    Return None if industry.parquet is absent, or an empty Series if the
    table exists but has no rows for the date.
    """
    if not (_DATA_DIR.get() / "industry.parquet").is_file():
        return None
    frame = _read("industry")
    return frame.loc[frame["date"].eq(pd.Timestamp(date))].set_index("code")["industry"]
