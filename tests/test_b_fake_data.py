"""成员 B 的真实假数据联调：仓库根目录的 data/fake/ + src/data/loader.py。

1. 通过 B 的 loader.py 读出的值，逐项对照 B 自己的 loader_walkthrough.ipynb 输出（证明读取正确）。
2. 用这份数据跑本模块的整条处理链，并检查覆盖汇总。

前提（缺一项就跳过并写明原因，不会改用别的数据或读取器）：
    · 仓库里有 data/fake/ 和 src/data/loader.py（B 提供）
    · 装有 pyarrow（读 parquet）
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_tools as ft
from support.demo_returns import demo_holding_returns, legacy_next_rebalance_mature_dates  # R3：测试专用

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fake"
LOADER = ROOT / "src" / "data" / "loader.py"

if not (DATA / "calendar.parquet").is_file():
    pytest.skip(f"仓库里没有 B 的假数据 {DATA}（B 提供后再运行）", allow_module_level=True)
if not LOADER.is_file():
    pytest.skip(f"仓库里没有 B 的读取模块 {LOADER}", allow_module_level=True)
try:
    pd.read_parquet(DATA / "calendar.parquet")
except ImportError as exc:
    pytest.skip(f"读不了 parquet（需要 pip install pyarrow）：{exc}", allow_module_level=True)


RETURNS = ROOT / "src" / "data" / "returns.py"


def _holding_returns(L, B, rd):
    """R3：仓库里有 B 的 returns.py 时用 get_holding_returns()；否则用测试专用的演示函数（只为测试）。"""
    if RETURNS.is_file():
        from src.data import returns as mod
        assert mod.loader is L, "测试与收益模块必须使用同一个 loader 实例"
        with L.use_data_dir(DATA):
            return mod.get_holding_returns()
    return demo_holding_returns(B["open_adj"], rd, B["calendar"])[0]


@pytest.fixture(scope="module")
def L():
    from src.data import loader as mod
    with mod.use_data_dir(DATA):
        yield mod


def test_matches_b_notebook_outputs(L):
    cal = L.get_calendar()
    assert len(cal) == 732
    assert list(cal[:5].strftime("%Y-%m-%d")) == ["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-08", "2015-01-09"]
    me = L.get_rebalance_dates("2016-04-01", "2016-08-31")
    assert list(me.strftime("%Y-%m-%d")) == ["2016-04-29", "2016-05-31", "2016-06-30", "2016-07-29", "2016-08-31"]
    assert len(L.get_rebalance_dates("2016-04-01", "2016-04-15")) == 0
    d = me[0]
    members, universe = L.get_members(d), L.get_universe(d)
    assert (len(members), len(universe)) == (30, 29)
    assert sorted(set(members) - set(universe)) == ["sh.600000"]
    close = L.get_panel("close_adj", "2016-05-25", "2016-05-31", codes=["sh.600000", "sh.600001"])
    np.testing.assert_allclose(close["sh.600000"], [12.226060, 11.842463, 11.895412, 11.909796, 11.981403], atol=1e-6)
    np.testing.assert_allclose(close["sh.600001"], [17.668146, 17.682433, 17.746972, 17.743397, 17.733879], atol=1e-6)
    np.testing.assert_allclose(L.get_index("hs300_close", "2016-05-25", "2016-05-31"),
                               [2907.612798, 2874.736288, 2844.603669, 2864.738577, 2899.568120], atol=1e-6)
    np.testing.assert_allclose(L.get_index("bench_tr", "2016-05-25", "2016-05-31"),
                               [1.015900, 1.004474, 0.994005, 1.001101, 1.013333], atol=1e-6)
    t0 = L.get_tradable(d).loc["sh.600000"]
    t1 = L.get_tradable(me[1]).loc["sh.600001"]
    assert (bool(t0.suspended), bool(t0.limit_up_open), bool(t0.limit_down_open)) == (True, False, False)
    assert (bool(t1.suspended), bool(t1.limit_up_open), bool(t1.limit_down_open)) == (False, True, False)
    ind = L.get_industry(d)
    assert list(ind.head()) == ["模拟行业1", "模拟行业2", "模拟行业3", "模拟行业4", "模拟行业5"]


def test_full_pipeline_on_b_fake_data(L):
    B = ft.collect_inputs(L, raw_fields=["pe_ttm", "pb_mrq", "turn"])
    rd = B["rebalance_dates"]
    assert (len(rd), rd[0], rd[-1]) == (36, pd.Timestamp("2015-01-30"), pd.Timestamp("2017-12-29"))
    assert (B["log"]["skipped"] == "").all() and (B["log"]["n_industry"] > 0).all()
    assert B["coverage"]["complete"] and B["coverage"]["n_loaded"] == 36
    assert B["universe"]["code"].str.match(r"^s[hz]\.\d{6}$").all()
    assert (B["raw"]["turn"].dropna() < 1).all()
    z, log = ft.process_panel(B["raw"], B["float_mv"], B["industry"], {"pe_ttm": 1, "pb_mrq": 1, "turn": 1})
    assert z.shape == (1043, 5) and (log["neutralize_status"] == "ok").all() and log["industry_used"].all()
    for _, g in z.groupby("date"):                                   # 处理后每期每列均值 0、标准差 1
        np.testing.assert_allclose(g[["pe_ttm", "pb_mrq", "turn"]].mean(), 0, atol=1e-10)
        np.testing.assert_allclose(g[["pe_ttm", "pb_mrq", "turn"]].std(ddof=1), 1, atol=1e-10)
    hr = _holding_returns(L, B, rd)
    full = hr.isna().all(axis=1)
    assert list(hr.index[full]) == [pd.Timestamp("2017-11-30"), pd.Timestamp("2017-12-29")]   # 数据到头，持有期未走完
    ic = ft.ic_series(z, hr, mature=ft.mature_dates(rd, B["calendar"]))
    assert ic["status"].value_counts().to_dict() == {"ok": 102, "return_all_missing": 6}
    st = ft.ic_stats(ic)
    assert (st["n"] == 34).all() and (st["t_stat"].abs() < 2).all()   # 随机数据：不应显著
