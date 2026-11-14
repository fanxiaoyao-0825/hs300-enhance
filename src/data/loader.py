"""Read the agreed parquet tables without making network requests."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import hashlib

import pandas as pd


class DataGapError(KeyError):
    """R6: verified membership data gap, compatible with existing KeyError handlers."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR: ContextVar[Path] = ContextVar("hs300_data_dir", default=ROOT / "data/processed")


@contextmanager
def use_data_dir(data_dir: str | Path) -> Iterator[None]:
    """Bind one data directory for the current run."""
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
    """Return the trading sessions in ascending order."""
    return pd.DatetimeIndex(_read("calendar", ["date"])["date"], name="date")


def get_rebalance_dates(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Select actual month ends from the calendar before restricting the range."""
    calendar = get_calendar()
    month_ends = calendar[~calendar.to_period("M").duplicated(keep="last")]
    return month_ends[(month_ends >= pd.Timestamp(start)) & (month_ends <= pd.Timestamp(end))]


def get_panel(
    field: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    codes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return a date-by-security view of one daily field."""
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
        raise DataGapError(f"No verified membership snapshot for {date.date()}", kind="missing_snapshot")
    return selected.tolist()


def get_universe(date: str | pd.Timestamp) -> list[str]:
    day = pd.Timestamp(date)
    if day not in get_rebalance_dates(day, day):
        raise ValueError(f"Not a rebalance date: {day.date()}")
    # An empty but valid universe is distinguishable from a missing snapshot.
    members = get_members(day)
    manifest = _DATA_DIR.get() / "coverage.json"
    if manifest.is_file():
        coverage = json.loads(manifest.read_text(encoding="utf-8"))
        if coverage.get("release") == "real_sample":
            known = coverage["known_universe_rows_by_month"][day.date().isoformat()]
            expected = coverage.get("expected_universe_rows_by_month", {}).get(day.date().isoformat(), len(members))
            missing_windows = coverage.get("missing_listing_window_by_month", {}).get(day.date().isoformat(), 0)
            if known != expected or expected != len(members) or missing_windows:
                raise DataGapError(f"Incomplete universe for {day.date()}: {known}/{expected} verified; {missing_windows} unknown listing windows", kind="incomplete_coverage")
    return _codes("universe", day)


def get_members(date: str | pd.Timestamp) -> list[str]:
    return _codes("hs300_members", pd.Timestamp(date))


def get_index(
    field: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.Series:
    frame = _read("index")
    if "date" in frame:
        frame = frame.set_index("date")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
    return frame.loc[start:end, field]


def get_tradable(date: str | pd.Timestamp, *, allow_unknown: bool = False) -> pd.DataFrame:
    day = pd.Timestamp(date)
    if day not in get_calendar():
        raise ValueError(f"Not a trading session: {day.date()}")
    root = _DATA_DIR.get()
    metadata_path = root / "tradable.metadata.json"
    coverage_path = root / "coverage.json"
    if not metadata_path.is_file() and coverage_path.is_file():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        if coverage.get("release") == "real_sample":
            raise ValueError("Missing tradability metadata for real sample; cannot verify source")
        if coverage.get("release") == "candidate":
            raise ValueError(
                "This price-only candidate intentionally has no tradability sidecars; "
                "complete §4B before requesting tradability")
    if metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if meta.get("formal_release") is not True and not allow_unknown:
            raise ValueError("Provisional tradability requires explicit allow_unknown=True for review")
        for name, field in (("daily.parquet", "daily_sha256"), ("tradable.parquet", "tradable_sha256")):
            digest = hashlib.sha256()
            with (root / name).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != meta.get(field):
                raise ValueError(f"Tradability candidate fingerprint mismatch: {name}")
    frame = _read("tradable")
    result = frame.loc[frame["date"].eq(day)].set_index("code").drop(columns="date")
    if result.empty:
        raise KeyError(f"No tradability rows for trading session {day.date()}")
    unknown = result[["suspended", "limit_up_open", "limit_down_open"]].isna().any(axis=1)
    if unknown.any() and not allow_unknown:
        raise ValueError(f"Tradability has {int(unknown.sum())}/{len(result)} unknown rows on {pd.Timestamp(date).date()}; "
                         "inspect with allow_unknown=True; never treat unknown as tradable")
    return result


def get_industry(date: str | pd.Timestamp) -> pd.Series | None:
    if not (_DATA_DIR.get() / "industry.parquet").is_file():
        return None
    frame = _read("industry")
    return frame.loc[frame["date"].eq(pd.Timestamp(date))].set_index("code")["industry"]
