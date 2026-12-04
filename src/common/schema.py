"""R12 row-table field, composite-key and ordering checks.

validate_table(name, frame) raises ValueError on invalid input and returns None.
Date-indexed wide tables may use a DatetimeIndex named ``date`` instead of a
date column. This module does not validate financial values, units or coverage.
"""
from pathlib import PurePath
import pandas as pd

UNIQUE_KEYS = {
    'calendar': ('date',), 'hs300_members': ('date', 'code'),
    'membership_daily': ('date', 'code'), 'universe': ('date', 'code'),
    'daily': ('date', 'code'), 'index': ('date',), 'tradable': ('date', 'code'),
    'industry': ('date', 'code'), 'timing': ('date',), 'regime': ('date',),
    'overheat_daily': ('date', 'code'), 'overheat_flags': ('date', 'code'),
    'factors_raw': ('date', 'code'), 'factors_z': ('date', 'code'),
    'ic': ('date', 'factor'), 'factor_weights': ('date', 'method', 'factor'),
    'scores': ('date', 'method', 'code'),
    'selection': ('date', 'method', 'filter_on', 'code'),
    'nav': ('date',), 'positions': ('date', 'code'),
    'trades': ('date', 'trade_id'), 'unfilled': ('date', 'order_id'),
}

REQUIRED_FIELDS = {
    'calendar': ('date',), 'hs300_members': ('date', 'code'),
    'membership_daily': ('date', 'code'), 'universe': ('date', 'code'),
    'daily': ('date', 'code', 'open_adj', 'high_adj', 'low_adj', 'close_adj',
              'open_raw', 'close_raw', 'preclose_raw', 'volume', 'amount',
              'turn', 'pe_ttm', 'pb_mrq', 'float_mv', 'is_st', 'tradestatus', 'list_days'),
    'index': ('date', 'hs300_open', 'hs300_close', 'bench_tr', 'bench_source'),
    'tradable': ('date', 'code', 'suspended', 'limit_up_open', 'limit_down_open'),
    'industry': ('date', 'code', 'industry'),
    'timing': ('date', 'kf_level', 'kf_slope', 'ma20', 'ma60', 'dif', 'dea', 'votes', 'raw_position', 'position'),
    'regime': ('date', 'regime', 'vol20', 'vol_pct'),
    'overheat_daily': ('date', 'code', 'A', 'a', 'X', 'down', 'hot_and_down'),
    'overheat_flags': ('date', 'code'),
    'factors_raw': ('date', 'code', 'EP', 'BP', 'MOM', 'REV', 'LowBeta'),
    'factors_z': ('date', 'code', 'EP', 'BP', 'MOM', 'REV', 'LowBeta'),
    'ic': ('date', 'factor', 'rank_ic', 'mature_date'),
    'factor_weights': ('date', 'method', 'factor', 'weight', 'fallback'),
    'scores': ('date', 'method', 'code', 'score', 'rank'),
    'selection': ('date', 'method', 'filter_on', 'code'),
    'nav': ('date', 'nav', 'cash', 'mv', 'exposure', 'turnover', 'cost'),
    'positions': ('date', 'code', 'shares', 'close_adj', 'mv', 'weight'),
    'trades': ('date', 'trade_id', 'code', 'side', 'price', 'shares', 'amount', 'commission', 'stamp_tax', 'slippage', 'reason'),
    'unfilled': ('date', 'order_id', 'code', 'side', 'reason'),
}


def validate_table(name: str, frame: pd.DataFrame) -> None:
    """Validate known table by stem or filename; key order is the sort order.

    For date-indexed tables, a DatetimeIndex named date is accepted. A date
    column and date index at the same time is ambiguous and is rejected.
    Additional non-key columns are permitted. Empty frames with required
    columns are structurally valid; this check does not certify coverage.
    """
    table = PurePath(name).stem
    if table not in UNIQUE_KEYS:
        raise KeyError(f'Unknown row table: {name}')
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('frame must be a pandas DataFrame')
    if not frame.columns.is_unique:
        raise ValueError(f'{table}: duplicate column names')
    has_date_index = frame.index.name == 'date'
    if has_date_index and 'date' in frame.columns:
        raise ValueError(f'{table}: date exists as both index and column')
    if has_date_index:
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f'{table}: date index must be a DatetimeIndex')
        data = frame.reset_index()
    else:
        data = frame
    missing = [field for field in REQUIRED_FIELDS[table] if field not in data.columns]
    if missing:
        raise ValueError(f'{table}: missing required fields {missing}')
    keys = list(UNIQUE_KEYS[table])
    key_data = data[keys]
    missing_key = key_data.isna()
    for key in keys:
        if pd.api.types.is_string_dtype(key_data[key].dtype) or key_data[key].dtype == object:
            missing_key[key] |= key_data[key].map(lambda v: isinstance(v, str) and not v.strip())
    if missing_key.any().any():
        raise ValueError(f'{table}: missing or blank key values in {keys}')
    if key_data.duplicated().any():
        raise ValueError(f'{table}: duplicate composite key {keys}')
    try:
        order = pd.MultiIndex.from_frame(key_data)
        if not order.is_monotonic_increasing:
            raise ValueError(f'{table}: rows must be sorted by {keys}')
    except TypeError as exc:
        raise ValueError(f'{table}: key values are not comparable for sorting: {keys}') from exc
