"""与成员 B 读取接口的兼容性测试。

读取模块（明确列出，不自动搜索）
    · B-11-11-snapshot：tests/fixtures/ 下 B 11/11 交付的 loader.py 原样副本，用来固定接口版本；删掉该文件则跳过
    · repo-src-data-loader：仓库里的 src/data/loader.py；仓库里还没有时跳过并写明原因
数据：tests/b_like_tables.py 按 B 接口手册字段构造的内存表，通过替换 loader 的内部读文件函数
_read 送进 B 的读取代码。B 的公开函数逻辑全部原样执行。

这只能证明"按接口手册写的数据，经 B 的读取代码，能接上本模块"；
用 B 真实的 data/fake/ 联调见 tests/test_b_fake_data.py 和 Notebook 第 12 节。
"""

import json
import re
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_tools as ft
from support.demo_returns import demo_holding_returns, legacy_next_rebalance_mature_dates  # R3：测试专用
import b_like_tables

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
SNAPSHOT = HERE / "fixtures" / "b_loader_snapshot_2026-11-11.py"
REPO_LOADER = PROJECT_ROOT / "src" / "data" / "loader.py"
LOADERS = [
    pytest.param(SNAPSHOT, id="B-11-11-snapshot",
                 marks=pytest.mark.skipif(not SNAPSHOT.is_file(), reason="tests/fixtures/ 里没有 B 11/11 loader.py 副本")),
    pytest.param(REPO_LOADER, id="repo-src-data-loader",
                 marks=pytest.mark.skipif(not REPO_LOADER.is_file(), reason="仓库里还没有 src/data/loader.py")),
]


@pytest.fixture(params=LOADERS)
def b(request, tmp_path, monkeypatch):
    path = request.param
    spec = spec_from_file_location("b_loader_under_test", path)
    loader = module_from_spec(spec)
    spec.loader.exec_module(loader)
    tables = b_like_tables.build()

    def fake_read(name, columns=None):
        if name not in tables:
            raise FileNotFoundError(f"Missing {name} table")
        frame = tables[name].copy()
        if columns is not None:
            frame = frame[columns]
        if "date" in frame:
            frame["date"] = pd.to_datetime(frame["date"])
        return frame

    monkeypatch.setattr(loader, "_read", fake_read)
    (tmp_path / "industry.parquet").write_bytes(b"")   # 让 get_industry 的"文件存在"检查通过
    return loader, tmp_path, tables


def test_collect_inputs_shapes_and_edge_cases(b):
    loader, data_dir, _ = b
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pe_ttm", "pb_mrq", "turn"])
    assert len(X["rebalance_dates"]) == 36 and X["rebalance_dates"].isin(X["calendar"]).all()
    uni = X["universe"]
    u0429 = set(uni.loc[uni["date"] == pd.Timestamp("2016-04-29"), "code"])
    assert "sh.600000" not in u0429 and len(u0429) == 29            # 停牌：仍是成分但不在股票池
    assert X["universe"]["code"].str.match(r"^s[hz]\.\d{6}$").all()
    assert not X["universe"].duplicated().any()
    assert X["industry"] is not None
    assert X["industry"].loc[X["industry"]["date"] == pd.Timestamp("2016-06-30")].empty   # 当天行业表无行
    lg = X["log"].set_index("date")
    assert lg.loc[pd.Timestamp("2016-06-30"), "n_industry"] == 0 and (lg["skipped"] == "").all()
    assert list(X["raw"].columns) == ["date", "code", "pe_ttm", "pb_mrq", "turn"]
    assert (X["raw"]["turn"].dropna() < 1).all()


def test_full_chain_on_b_loader(b):
    loader, data_dir, _ = b
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pe_ttm", "pb_mrq", "turn"])
    z, log = ft.process_panel(X["raw"], X["float_mv"], X["industry"], {"pe_ttm": 1, "pb_mrq": 1, "turn": 1})
    # 行业表当天无行：这一天只做市值中性化（不会整天被剔掉），日志 industry_used = False
    jun = log[log["date"] == pd.Timestamp("2016-06-30")]
    assert (~jun["industry_used"]).all() and (jun["neutralize_status"] == "ok").all()
    assert log.loc[log["date"] != pd.Timestamp("2016-06-30"), "industry_used"].all()
    assert (z.groupby("date").size() >= 25).all()
    hr, sched = demo_holding_returns(X["open_adj"], X["rebalance_dates"], X["calendar"])
    # 2016-03-31 期：进入 2016-04-01，退出 2016-05-02（4/29 的下一交易日），sh.600000 退出日停牌 → NaN
    assert sched.loc[pd.Timestamp("2016-03-31"), "exit_date"] == pd.Timestamp("2016-05-02")
    assert np.isnan(hr.loc[pd.Timestamp("2016-03-31"), "sh.600000"])
    ic = ft.ic_series(z, hr, mature=ft.mature_dates(X["rebalance_dates"], X["calendar"]))
    assert set(ic["status"]) <= {"ok", "return_all_missing"}
    assert ic.query("status == 'ok'")["rank_ic"].between(-1, 1).all()
    ret, cnt, det, _gs = ft.quantile_returns(z, "pe_ttm", hr)
    assert set(det["status"]) <= {"ok", "return_all_missing"}
    assert (cnt[det["status"] == "ok"].sum(axis=1) >= 25).all()


def test_no_industry_file_means_size_only(b, tmp_path_factory):
    loader, _, _ = b
    empty_dir = tmp_path_factory.mktemp("no_industry")                # 没有 industry.parquet
    with loader.use_data_dir(empty_dir):
        assert loader.get_industry("2016-04-29") is None
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    assert X["industry"] is None
    z, log = ft.process_panel(X["raw"], X["float_mv"], None, {"pb_mrq": 1})
    assert (log["neutralize_status"] == "ok").all() and len(z) > 0


def test_incomplete_coverage_month_is_skipped_and_logged(b):
    loader, data_dir, tables = b
    counts = tables["hs300_members"].groupby("date").size()
    known = {d.date().isoformat(): int(n) for d, n in counts.items()}
    known["2016-05-31"] = 10                                          # 这个月覆盖不完整
    (data_dir / "coverage.json").write_text(
        json.dumps({"release": "real_sample", "known_universe_rows_by_month": known}), encoding="utf-8")
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    lg = X["log"].set_index("date")
    assert lg.loc[pd.Timestamp("2016-05-31"), "skipped"].startswith(("KeyError", "DataGapError"))
    assert X["universe"].loc[X["universe"]["date"] == pd.Timestamp("2016-05-31")].empty
    assert (lg.drop(pd.Timestamp("2016-05-31"))["skipped"] == "").all()
    assert lg.loc[pd.Timestamp("2016-05-31"), "status"] == "incomplete_coverage"
    cov = X["coverage"]
    assert (cov["n_expected"], cov["n_loaded"], cov["n_skipped"], cov["complete"]) == (36, 35, 1, False)
    text = ft.describe_coverage(cov)
    assert "数据不齐全" in text and "2016-05-31" in text and "数据齐全：" not in text


# ---------------------------------------------------------------------------
# 11/12 新增：缺失月份的记录、非预期错误、可选的 on_gap="raise"
# ---------------------------------------------------------------------------

def _write_coverage(data_dir, tables, override=None, drop_field=False):
    counts = tables["hs300_members"].groupby("date").size()
    known = {d.date().isoformat(): int(n) for d, n in counts.items()}
    known.update(override or {})
    body = {"release": "real_sample"} if drop_field else {"release": "real_sample", "known_universe_rows_by_month": known}
    (data_dir / "coverage.json").write_text(json.dumps(body), encoding="utf-8")


def test_normal_data_is_reported_complete(b):
    loader, data_dir, _ = b
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    lg = X["log"]
    assert list(lg.columns) == ["date", "n_universe", "n_industry", "status", "skipped"]
    assert (lg["status"] == "ok").all() and (lg["skipped"] == "").all()
    cov = X["coverage"]
    assert (cov["n_expected"], cov["n_loaded"], cov["n_skipped"], cov["complete"]) == (36, 36, 0, True)
    assert cov["skipped"].empty
    assert ft.describe_coverage(cov).splitlines() == [
        "调仓日 2015-01-30 ~ 2017-12-29：应有 36 个，实际读取 36 个，跳过 0 个",
        "数据齐全：所有调仓日都读到了股票池"]


def test_missing_membership_snapshot_is_skipped_and_logged(b, monkeypatch):
    loader, data_dir, tables = b
    gap = pd.Timestamp("2016-08-31")
    tables["hs300_members"] = tables["hs300_members"].loc[lambda d: pd.to_datetime(d["date"]) != gap]
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    lg = X["log"].set_index("date")
    assert lg.loc[gap, "status"] == "missing_snapshot"
    assert lg.loc[gap, "skipped"].startswith(("KeyError", "DataGapError")) and "No verified membership snapshot" in lg.loc[gap, "skipped"]
    cov = X["coverage"]
    assert cov["complete"] is False and list(cov["skipped"]["date"]) == [gap]
    assert gap not in set(X["raw"]["date"]) and gap in set(X["rebalance_dates"])   # 应有的调仓日里仍保留


def test_gap_month_is_visible_downstream(b):
    """缺口月份在五分组结果里整行消失；用 rebalance_dates 作 expected_dates 后，累计净值会把它标成缺口。"""
    loader, data_dir, tables = b
    gap = pd.Timestamp("2016-05-31")
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    z, _ = ft.process_panel(X["raw"], X["float_mv"], X["industry"], {"pb_mrq": 1})
    hr, _ = demo_holding_returns(X["open_adj"], X["rebalance_dates"], X["calendar"])
    ret, _, _, _gs = ft.quantile_returns(z, "pb_mrq", hr)
    assert gap not in ret.index                                                  # 不加处理时看不见
    _, info = ft.cumulative_returns(ret, expected_dates=X["rebalance_dates"], return_info=True)   # R5 + R11
    assert (info["status"].loc[gap] == "missing").all()
    seg = info["segment"]
    assert (seg.loc[pd.Timestamp("2016-06-30")] == seg.loc[pd.Timestamp("2016-04-29")] + 1).all()   # 缺口后另起一段
    assert not info["summary"]["continuous"].any()
    st = ft.ic_stats(ft.ic_series(z, hr))
    assert st.loc["pb_mrq", "n"] < X["coverage"]["n_expected"]


def test_unexpected_keyerror_is_not_treated_as_gap(b):
    """coverage.json 缺字段 → B 的代码抛普通 KeyError：这是数据/程序错误，不能当成"缺了一个月"跳过。"""
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, drop_field=True)
    with loader.use_data_dir(data_dir), pytest.raises(KeyError) as ei:
        ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    notes = "\n".join(getattr(ei.value, "__notes__", []))
    assert "非预期错误" in notes and "2015-01-30" in notes and "get_universe('2015-01-30')" in notes


def test_unexpected_valueerror_is_raised(b, monkeypatch):
    loader, data_dir, _ = b
    orig = loader.get_universe

    def broken(date):
        if pd.Timestamp(date) == pd.Timestamp("2016-03-31"):
            raise ValueError("Not a rebalance date: 2016-03-31")
        return orig(date)

    monkeypatch.setattr(loader, "get_universe", broken)
    with loader.use_data_dir(data_dir), pytest.raises(ValueError, match="Not a rebalance date") as ei:
        ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    assert "2016-03-31" in "\n".join(ei.value.__notes__)


def test_on_gap_raise_stops_at_first_gap(b):
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    with loader.use_data_dir(data_dir), pytest.raises(KeyError, match="Incomplete universe") as ei:
        ft.collect_inputs(loader, raw_fields=["pb_mrq"], on_gap="raise")
    assert "on_gap='raise'" in "\n".join(ei.value.__notes__)
    with loader.use_data_dir(data_dir):                                          # 没有缺口时与默认结果一致
        (data_dir / "coverage.json").unlink()
        a = ft.collect_inputs(loader, raw_fields=["pb_mrq"], on_gap="raise")
        d = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    pd.testing.assert_frame_equal(a["raw"], d["raw"])
    pd.testing.assert_frame_equal(a["log"], d["log"])


def test_on_gap_rejects_unknown_value(b):
    loader, data_dir, _ = b
    with loader.use_data_dir(data_dir), pytest.raises(ValueError, match="on_gap"):
        ft.collect_inputs(loader, on_gap="ignore")


# ---------------------------------------------------------------------------
# 11/14：R6 —— B 加入 DataGapError 之后按类型识别；读文件失败等必须原样抛出
# ---------------------------------------------------------------------------

def _install_gap_class(loader, monkeypatch, with_kind=True):
    """模拟 B 按 R6 加入 DataGapError(KeyError)：两种缺口改抛它（可带 kind 属性）。"""
    class DataGapError(KeyError):
        def __init__(self, msg, kind=None):
            super().__init__(msg)
            if kind is not None:
                self.kind = kind
    monkeypatch.setattr(loader, "DataGapError", DataGapError, raising=False)
    orig = loader.get_universe

    def wrapped(date):
        try:
            return orig(date)
        except KeyError as exc:
            msg = exc.args[0] if exc.args else ""
            if isinstance(msg, str) and msg.startswith("Incomplete universe"):
                raise DataGapError("月份覆盖不完整（措辞已改）", "incomplete_coverage" if with_kind else None) from exc
            raise
    monkeypatch.setattr(loader, "get_universe", wrapped)
    return DataGapError


def test_datagaperror_kind_is_used(b, monkeypatch):
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    _install_gap_class(loader, monkeypatch, with_kind=True)
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    lg = X["log"].set_index("date")
    assert lg.loc[pd.Timestamp("2016-05-31"), "status"] == "incomplete_coverage"   # 措辞改了也认得（按 kind）
    assert X["coverage"]["gap_detection"] == "DataGapError" and X["coverage"]["n_skipped"] == 1


def test_datagaperror_without_kind_is_still_a_gap(b, monkeypatch):
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    _install_gap_class(loader, monkeypatch, with_kind=False)
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    assert X["log"].set_index("date").loc[pd.Timestamp("2016-05-31"), "status"] == "data_gap"
    assert X["coverage"]["complete"] is False


def test_with_datagaperror_plain_keyerror_text_is_not_a_gap(b, monkeypatch):
    """B 已有 DataGapError 时只认类型：普通 KeyError 即使带过渡期文字，也必须原样抛出。"""
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    if not hasattr(loader, "DataGapError"):
        monkeypatch.setattr(loader, "DataGapError", type("DataGapError", (KeyError,), {}), raising=False)
    def plain_error(date):
        if pd.Timestamp(date) == pd.Timestamp("2016-05-31"):
            raise KeyError("Incomplete universe: plain error")
        return original(date)
    original = loader.get_universe
    # Use an ordinary KeyError on the chosen day without also creating a
    # genuine gap in the source data.
    (data_dir / "coverage.json").unlink()
    monkeypatch.setattr(loader, "get_universe", plain_error)
    with loader.use_data_dir(data_dir), pytest.raises(KeyError, match="Incomplete universe") as ei:
        ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    assert "非预期错误" in "\n".join(ei.value.__notes__)


def test_transition_prefix_detection_reported(b):
    loader, data_dir, tables = b
    _write_coverage(data_dir, tables, {"2016-05-31": 10})
    with loader.use_data_dir(data_dir):
        X = ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    expected = "DataGapError" if hasattr(loader, "DataGapError") else "message_prefix"
    assert X["coverage"]["gap_detection"].startswith(expected)


def test_file_read_failure_is_raised(b, monkeypatch):
    loader, data_dir, _ = b

    def broken(date):
        raise FileNotFoundError("hs300_members.parquet")

    monkeypatch.setattr(loader, "get_universe", broken)
    with loader.use_data_dir(data_dir), pytest.raises(FileNotFoundError) as ei:
        ft.collect_inputs(loader, raw_fields=["pb_mrq"])
    assert "2015-01-30" in "\n".join(ei.value.__notes__)
