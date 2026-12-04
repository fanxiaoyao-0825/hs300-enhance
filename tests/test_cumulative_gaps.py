"""【统一稿 R11】累计净值分段累计（cumulative_returns）。所有期望值都可以手算。

规则：缺失期为 NaN，不当 0、不跨缺口连乘；缺口后第一个有效期另起一段，从 1 开始累计；
开头缺失从第一个有效期开始第 1 段；结尾缺失记 NaN、不另起段。
"""

import numpy as np
import pandas as pd
import pytest

import factor_tools as ft

DATES = pd.date_range("2016-01-31", periods=6, freq="ME")


def _one(values, dates=None):
    idx = DATES[: len(values)] if dates is None else pd.DatetimeIndex(dates)
    return pd.DataFrame({1: values}, index=idx)


def _run(values):
    r = _one(values)
    cum, info = ft.cumulative_returns(r, return_info=True)
    pd.testing.assert_frame_equal(cum, ft.cumulative_returns(r))                 # 加 return_info 不改数值
    return cum[1].tolist(), info["status"][1].tolist(), info["segment"][1].tolist(), info["summary"].loc[1]


def _nan_eq(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert (np.isnan(g) and np.isnan(w)) or g == pytest.approx(w), (got, want)


def test_continuous_same_as_plain_compounding():
    cum, st, seg, sm = _run([0.10, 0.20, -0.10])
    _nan_eq(cum, [1.10, 1.32, 1.188])                                           # 1.1×1.2=1.32，×0.9=1.188
    assert st == ["ok"] * 3 and seg == [1.0] * 3
    assert sm["continuous"] and sm["n_segments"] == 1 and sm["n_missing"] == 0


def test_first_period_missing():
    cum, st, seg, sm = _run([np.nan, 0.10, 0.10])
    _nan_eq(cum, [np.nan, 1.10, 1.21])
    assert st == ["missing", "ok", "ok"]
    _nan_eq(seg, [np.nan, 1, 1])
    assert sm["n_leading_missing"] == 1 and sm["n_segments"] == 1 and sm["continuous"]


def test_middle_missing_starts_new_segment():
    cum, st, seg, sm = _run([0.10, np.nan, 0.10])
    _nan_eq(cum, [1.10, np.nan, 1.10])                                          # 统一稿 R11 的例子
    assert st == ["ok", "missing", "ok"]
    _nan_eq(seg, [1, np.nan, 2])
    assert sm["n_segments"] == 2 and not sm["continuous"] and sm["first_internal_gap"] == DATES[1]


def test_consecutive_missing_then_recovery():
    cum, st, seg, sm = _run([0.10, np.nan, np.nan, 0.10, 0.20])
    _nan_eq(cum, [1.10, np.nan, np.nan, 1.10, 1.32])                            # 恢复后段内继续累计
    _nan_eq(seg, [1, np.nan, np.nan, 2, 2])
    assert sm["n_internal_missing"] == 2 and sm["n_segments"] == 2


def test_several_gaps_several_segments():
    cum, st, seg, sm = _run([0.10, np.nan, -0.10, np.nan, 0.50, 0.10])
    _nan_eq(cum, [1.10, np.nan, 0.90, np.nan, 1.50, 1.65])
    _nan_eq(seg, [1, np.nan, 2, np.nan, 3, 3])
    assert sm["n_segments"] == 3


def test_trailing_missing_no_new_segment():
    cum, st, seg, sm = _run([0.10, 0.10, np.nan])                               # 样本末尾持有期没走完
    _nan_eq(cum, [1.10, 1.21, np.nan])
    _nan_eq(seg, [1, 1, np.nan])
    assert sm["n_trailing_missing"] == 1 and sm["continuous"] and sm["n_segments"] == 1


def test_all_missing_group():
    cum, st, seg, sm = _run([np.nan, np.nan])
    assert all(np.isnan(cum)) and st == ["missing", "missing"]
    assert sm["n_segments"] == 0 and not sm["continuous"]


def test_groups_are_independent():
    r = pd.DataFrame({1: [0.10, np.nan, 0.10], 2: [0.0, 0.10, 0.10]}, index=DATES[:3])
    cum, info = ft.cumulative_returns(r, return_info=True)
    _nan_eq(cum[1].tolist(), [1.10, np.nan, 1.10])
    _nan_eq(cum[2].tolist(), [1.0, 1.10, 1.21])
    assert info["summary"]["continuous"].tolist() == [False, True]


def test_expected_dates_reveal_vanished_month():
    """R5 + R11：上游跳过的月份在组收益表里整行消失；传入应有的调仓日后显示为缺口并分段。"""
    r = _one([0.10, 0.10], dates=[DATES[0], DATES[2]])                            # 2 月整行消失
    cum, info = ft.cumulative_returns(r, expected_dates=DATES[:3], return_info=True)
    assert list(cum.index) == list(DATES[:3])
    _nan_eq(cum[1].tolist(), [1.10, np.nan, 1.10])
    assert info["status"][1].tolist() == ["ok", "missing", "ok"]
    plain = ft.cumulative_returns(r)                                              # 不传时看不出缺口
    _nan_eq(plain[1].tolist(), [1.10, 1.21])


def test_expected_dates_rejects_unknown_dates():
    r = _one([0.10, 0.10], dates=[DATES[0], DATES[4]])
    with pytest.raises(ValueError, match="不在 expected_dates"):
        ft.cumulative_returns(r, expected_dates=DATES[:3])


def test_duplicate_dates_rejected():
    r = pd.DataFrame({1: [0.1, 0.1]}, index=[DATES[0], DATES[0]])
    with pytest.raises(ValueError):
        ft.cumulative_returns(r)
