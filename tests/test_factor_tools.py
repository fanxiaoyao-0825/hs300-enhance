"""factor_tools 单元测试（离线，不读任何外部数据）。

运行（在审阅目录 review/2026-11-11-factor-tools/ 下）：
    python -m pytest tests -q

编号对应提示词"测试与验收"第 1–6 条；第 7 条（Notebook 执行）见 test_notebook_exec.py。
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import factor_tools as ft
from support.demo_returns import demo_holding_returns, legacy_next_rebalance_mature_dates  # R3：测试专用

C = [f"sh.6000{i:02d}" for i in range(30)]


# =============================================================================
# 1. MAD 去极值
# =============================================================================
class TestMadWinsorize:
    def test_hand_example_upper(self):
        s = pd.Series([1, 2, 3, 4, 1000, np.nan], index=C[:6], dtype=float)
        out, info = ft.mad_winsorize(s, return_info=True)
        # 中位数 3；|x−3| = [2,1,0,1,997] → MAD = 1；上界 = 3 + 3×1.4826×1 = 7.4478
        assert info["median"] == 3 and info["mad"] == 1
        assert out.iloc[4] == pytest.approx(7.4478)
        assert out.iloc[:4].tolist() == [1, 2, 3, 4]
        assert np.isnan(out.iloc[5])
        assert info["n_clipped_high"] == 1 and info["n_clipped_low"] == 0

    def test_hand_example_lower(self):
        s = pd.Series([-1000, 1, 2, 3, 4], index=C[:5], dtype=float)
        out = ft.mad_winsorize(s)
        # 中位数 2；|x−2| = [1002,1,0,1,2] → MAD = 1；下界 = 2 − 4.4478
        assert out.iloc[0] == pytest.approx(2 - 3 * 1.4826)

    def test_mad_zero_returns_unchanged(self):
        s = pd.Series([5, 5, 5, 5, 9], index=C[:5], dtype=float)
        out, info = ft.mad_winsorize(s, return_info=True)
        assert info["status"] == "mad_zero"
        assert out.equals(s)

    def test_empty_and_all_nan(self):
        out, info = ft.mad_winsorize(pd.Series([np.nan, np.nan], index=C[:2]), return_info=True)
        assert info["status"] == "empty" and out.isna().all()
        out, info = ft.mad_winsorize(pd.Series([], dtype=float), return_info=True)
        assert info["status"] == "empty" and len(out) == 0

    def test_inf_becomes_nan_never_output_inf(self):
        s = pd.Series([1, 2, 3, np.inf, -np.inf], index=C[:5], dtype=float)
        out = ft.mad_winsorize(s)
        assert np.isfinite(out.dropna()).all() and out.isna().sum() == 2

    def test_duplicate_codes_raise(self):
        with pytest.raises(ValueError, match="重复"):
            ft.mad_winsorize(pd.Series([1.0, 2.0], index=["sh.600000", "sh.600000"]))

    def test_index_order_preserved(self):
        s = pd.Series([3.0, 1.0, 2.0], index=["sh.600002", "sh.600000", "sh.600001"])
        assert list(ft.mad_winsorize(s).index) == list(s.index)


# =============================================================================
# 2. 缺失值与 z-score
# =============================================================================
class TestFillMissing:
    def test_industry_then_overall_median(self):
        s = pd.Series([1.0, 3.0, np.nan, 10.0, np.nan, np.nan], index=C[:6])
        ind = pd.Series(["银行", "银行", "银行", "医药", "券商", np.nan], index=C[:6])
        out, info = ft.fill_missing(s, ind, return_info=True)
        assert out.iloc[2] == 2.0       # 银行中位数 (1+3)/2
        assert out.iloc[4] == 3.0       # 券商全缺 → 全体原始中位数 median(1,3,10)
        assert out.iloc[5] == 3.0       # 没有行业 → 全体中位数
        method = info.pop("method")
        assert info == {"n_missing": 3, "n_filled_industry": 1, "n_filled_overall": 2,
                        "n_still_missing": 0, "used_industry": True}
        assert method.tolist() == ["original", "original", "industry_median", "original",
                                   "overall_median", "overall_median"]          # R8 逐股记录

    def test_no_industry(self):
        s = pd.Series([1.0, np.nan, 3.0], index=C[:3])
        assert ft.fill_missing(s, None).iloc[1] == 2.0

    def test_all_missing_kept_nan(self):
        out, info = ft.fill_missing(pd.Series([np.nan] * 3, index=C[:3]), return_info=True)
        assert out.isna().all() and info["n_still_missing"] == 3


class TestZscore:
    def test_hand_values_ddof1(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan], index=C[:5])
        z, info = ft.zscore(s, return_info=True)
        sd = math.sqrt(((1 - 2.5) ** 2 + (2 - 2.5) ** 2 + (3 - 2.5) ** 2 + (4 - 2.5) ** 2) / 3)
        assert info["ddof"] == 1 and info["std"] == pytest.approx(sd)
        assert z.iloc[0] == pytest.approx((1 - 2.5) / sd)
        assert z.dropna().mean() == pytest.approx(0) and z.dropna().std(ddof=1) == pytest.approx(1)
        assert np.isnan(z.iloc[4])

    def test_constant(self):
        z, info = ft.zscore(pd.Series([2.0, 2.0, 2.0, np.nan], index=C[:4]), return_info=True)
        assert info["status"] == "constant"
        assert z.iloc[:3].tolist() == [0.0, 0.0, 0.0] and np.isnan(z.iloc[3])

    def test_insufficient(self):
        z, info = ft.zscore(pd.Series([1.0, 2.0, np.nan], index=C[:3]), return_info=True)
        assert info["status"] == "insufficient" and z.isna().all()

    def test_inf(self):
        z = ft.zscore(pd.Series([1.0, 2.0, 3.0, np.inf], index=C[:4]))
        assert np.isnan(z.iloc[3]) and np.isfinite(z.iloc[:3]).all()


# =============================================================================
# 3. 中性化
# =============================================================================
def _neutral_case(seed=0, n=60):
    rng = np.random.default_rng(seed)
    codes = [f"sz.{i:06d}" for i in range(n)]
    mv = pd.Series(np.exp(rng.normal(22, 1, n)), index=codes)
    ind = pd.Series(np.array(["A", "B", "C"])[np.arange(n) % 3], index=codes)
    own = pd.Series(rng.normal(0, 0.3, n), index=codes)
    y = 0.8 * np.log(mv) + ind.map({"A": 1.0, "B": -1.0, "C": 0.0}) + own
    return y, mv, ind, own


class TestNeutralize:
    def test_with_industry(self):
        y, mv, ind, own = _neutral_case()
        r, info = ft.neutralize(y, mv, ind, return_info=True)
        assert abs(np.corrcoef(r, np.log(mv))[0, 1]) < 1e-10      # 与市值不相关
        assert r.groupby(ind).mean().abs().max() < 1e-10           # 各行业内均值 0
        # y = 市值、行业的线性部分 + own，所以 y 的残差应与 own 自身的残差完全相同
        pd.testing.assert_series_equal(r, ft.neutralize(own, mv, ind), check_exact=False, atol=1e-10)
        assert np.corrcoef(r, own)[0, 1] > 0.85                    # 留下的主要是"自身信息"
        assert info["reference_industry"] == "A" and info["n_params"] == 4 and info["rank"] == 4

    def test_size_only(self):
        y, mv, _, _ = _neutral_case()
        r, info = ft.neutralize(y, mv, None, return_info=True)
        assert info["n_params"] == 2 and abs(np.corrcoef(r, np.log(mv))[0, 1]) < 1e-10

    def test_missing_and_nonpositive_mv_excluded(self):
        y, mv, ind, _ = _neutral_case()
        mv = mv.copy()
        mv.iloc[0], mv.iloc[1], mv.iloc[2] = np.nan, 0.0, -5.0
        ind = ind.copy()
        ind.iloc[3] = np.nan
        r, info = ft.neutralize(y, mv, ind, return_info=True)
        assert r.iloc[:4].isna().all() and info["n_excluded"] == 4
        assert r.iloc[4:].notna().all()

    def test_insufficient_raise_and_nan(self):
        y, mv, ind, _ = _neutral_case(n=8)                         # 8 个样本、4 个参数 → 自由度 4 < 5
        with pytest.raises(ValueError, match="样本不足"):
            ft.neutralize(y, mv, ind)
        with pytest.warns(RuntimeWarning):
            r, info = ft.neutralize(y, mv, ind, errors="nan", return_info=True)
        assert r.isna().all() and info["status"] == "insufficient"

    def test_rank_deficient(self):
        y, mv, _, _ = _neutral_case()
        flat = pd.Series(1e9, index=mv.index)                      # ln(市值) 全相同 → 与截距共线
        with pytest.raises(ValueError, match="秩不足"):
            ft.neutralize(y, flat, None)

    def test_alignment_by_code_not_order(self):
        y, mv, ind, _ = _neutral_case()
        r1 = ft.neutralize(y, mv, ind)
        r2 = ft.neutralize(y.iloc[::-1], mv.sample(frac=1, random_state=1), ind.sample(frac=1, random_state=2))
        pd.testing.assert_series_equal(r1, r2.reindex(r1.index), check_exact=False, atol=1e-12)


class TestPipeline:
    def test_directions_required_and_valid(self):
        raw = pd.DataFrame({"x": np.arange(10.0)}, index=C[:10])
        mv = pd.Series(np.exp(np.linspace(20, 23, 10)), index=C[:10])
        with pytest.raises(ValueError, match="方向"):
            ft.process_cross_section(raw, mv, None, {})
        with pytest.raises(ValueError, match="方向"):
            ft.process_cross_section(raw, mv, None, {"x": 2})

    def test_direction_flips_sign_and_log(self):
        rng = np.random.default_rng(3)
        raw = pd.DataFrame({"x": rng.normal(size=30)}, index=C)
        mv = pd.Series(np.exp(rng.normal(22, 1, 30)), index=C)
        up, log = ft.process_cross_section(raw, mv, None, {"x": 1})
        dn, _ = ft.process_cross_section(raw, mv, None, {"x": -1})
        assert np.allclose(up["x"], -dn["x"])
        assert up["x"].mean() == pytest.approx(0, abs=1e-12) and up["x"].std() == pytest.approx(1)
        assert log.loc["x", "neutralize_status"] == "ok"

    def test_panel_duplicates_raise_and_drop_incomplete(self):
        dates = pd.to_datetime(["2016-01-29", "2016-02-29"])
        raw = pd.DataFrame([(d, c, float(i)) for d in dates for i, c in enumerate(C[:20])],
                           columns=["date", "code", "x"])
        mv = pd.DataFrame(np.exp(np.linspace(20, 23, 20))[None, :].repeat(2, 0), index=dates, columns=C[:20])
        mv.iloc[:, 0] = np.nan                                     # 一只股票缺市值 → 中性化后缺失 → 剔除
        z, log = ft.process_panel(raw, mv, None, {"x": 1})
        assert z.groupby("date").size().tolist() == [19, 19]
        assert list(z.columns) == ["date", "code", "x"]
        with pytest.raises(ValueError, match="重复"):
            ft.process_panel(pd.concat([raw, raw.iloc[:1]]), mv, None, {"x": 1})


# =============================================================================
# 4. RankIC、ICIR、t
# =============================================================================
class TestRankIC:
    def test_perfect_positive_and_negative(self):
        f = pd.Series(np.arange(30.0), index=C)
        assert ft.rank_ic(f, f * 3 + 1) == pytest.approx(1.0)
        assert ft.rank_ic(f, -f) == pytest.approx(-1.0)

    def test_ties_match_scipy(self):
        scipy_stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(5)
        f = pd.Series(rng.integers(0, 4, 30).astype(float), index=C)   # 大量并列
        r = pd.Series(rng.normal(size=30), index=C)
        expected = scipy_stats.spearmanr(f, r).statistic
        assert ft.rank_ic(f, r) == pytest.approx(expected)

    def test_alignment_by_code(self):
        rng = np.random.default_rng(6)
        f = pd.Series(rng.normal(size=30), index=C)
        r = pd.Series(rng.normal(size=30), index=C)
        assert ft.rank_ic(f, r) == pytest.approx(ft.rank_ic(f.iloc[::-1], r.sample(frac=1, random_state=0)))

    def test_missing_pairs_and_unmatched_codes(self):
        f = pd.Series(np.arange(30.0), index=C)
        r = pd.Series(np.arange(30.0), index=C)
        r.iloc[:5] = np.nan
        r2 = pd.concat([r, pd.Series([1.0], index=["sz.000001"])])   # 收益多出一只，因子里没有
        ic, info = ft.rank_ic(f, r2, return_info=True)
        assert info["n_pairs"] == 25 and ic == pytest.approx(1.0)

    def test_constant_insufficient_empty_duplicate(self):
        f = pd.Series(np.ones(30), index=C)
        r = pd.Series(np.arange(30.0), index=C)
        assert ft.rank_ic(f, r, return_info=True)[1]["status"] == "constant"
        assert ft.rank_ic(r.iloc[:5], r.iloc[:5], return_info=True)[1]["status"] == "insufficient"
        assert np.isnan(ft.rank_ic(pd.Series([], dtype=float), pd.Series([], dtype=float)))
        with pytest.raises(ValueError):
            ft.rank_ic(pd.Series([1.0, 2.0], index=["a", "a"]), r)


class TestICStats:
    def test_hand_example(self):
        v = [0.10, -0.05, 0.15, 0.08, 0.02]
        s = pd.Series(v, index=pd.date_range("2016-01-31", periods=5, freq=pd.offsets.MonthEnd()), name="EP")
        row = ft.ic_stats(s).loc["EP"]
        mean = 0.06
        std = math.sqrt(sum((x - mean) ** 2 for x in v) / 4)        # ≈ 0.0771
        assert row["n"] == 5 and row["ic_mean"] == pytest.approx(mean)
        assert row["ic_std"] == pytest.approx(std) and std == pytest.approx(0.0771, abs=1e-4)
        assert row["icir"] == pytest.approx(mean / std)
        assert row["t_stat"] == pytest.approx(mean / (std / math.sqrt(5)))
        assert row["pos_ratio"] == pytest.approx(0.8) and row["direction_hint"] == 1

    def test_nan_with_notes(self):
        s1 = pd.Series([0.05], index=[pd.Timestamp("2016-01-29")], name="A")
        r = ft.ic_stats(s1).loc["A"]
        assert np.isnan(r["icir"]) and "有效月份" in r["note"] and not r["passes"]
        s2 = pd.Series([0.03, 0.03, 0.03], index=pd.date_range("2016-01-31", periods=3, freq=pd.offsets.MonthEnd()), name="B")
        r = ft.ic_stats(s2).loc["B"]
        assert np.isnan(r["t_stat"]) and "标准差为 0" in r["note"]

    def test_window_and_nan_ignored(self):
        ic = pd.DataFrame({"date": pd.to_datetime(["2015-12-31", "2016-01-29", "2016-02-29", "2016-03-31"]),
                           "factor": "A", "rank_ic": [0.9, 0.05, np.nan, 0.07]})
        r = ft.ic_stats(ic, start="2016-01-01", end="2021-12-31").loc["A"]
        assert r["n"] == 2 and r["ic_mean"] == pytest.approx(0.06)


# =============================================================================
# 5. 五分组
# =============================================================================
def _long(date, values: dict):
    return pd.DataFrame({"date": pd.Timestamp(date), "code": list(values), "f": list(values.values())})


class TestQuantiles:
    def test_hand_example_equal_weight(self):
        codes = C[:10]
        fac = dict(zip(codes[::-1], range(1, 11)))                 # 故意倒序给出代码
        rets = pd.DataFrame([dict(zip(codes[::-1], [0.01 * k for k in range(1, 11)]))],
                            index=[pd.Timestamp("2016-01-29")])
        ret, cnt, det, _gs = ft.quantile_returns(_long("2016-01-29", fac), "f", rets)
        # 因子 1,2 → 第 1 组，收益 0.01、0.02 → 组收益 0.015；……；因子 9,10 → 第 5 组 0.095
        assert ret.iloc[0].tolist() == pytest.approx([0.015, 0.035, 0.055, 0.075, 0.095])
        assert cnt.iloc[0].tolist() == [2, 2, 2, 2, 2] and det["status"].iloc[0] == "ok"
        assert _gs["n_total"].tolist() == [2] * 5 and _gs["coverage"].tolist() == [1.0] * 5   # R10

    def test_cumulative_hand(self):
        """R11：缺失期 NaN，缺口后另起一段从 1 开始。"""
        r = pd.DataFrame({1: [0.10, np.nan, 0.10], 2: [-0.10, 0.20, 0.0]},
                         index=pd.date_range("2016-01-31", periods=3, freq=pd.offsets.MonthEnd()))
        cum = ft.cumulative_returns(r)
        assert cum[1].iloc[0] == pytest.approx(1.1) and np.isnan(cum[1].iloc[1])
        assert cum[1].iloc[2] == pytest.approx(1.10)               # 第 2 段：不当 0，也不跨缺口连乘
        assert cum[2].tolist() == pytest.approx([0.9, 1.08, 1.08])

    def test_ties_same_group_and_empty_groups_nan(self):
        codes = C[:10]
        vals = [1, 1, 1, 1, 1, 1, 2, 3, 4, 5]
        g = ft.quantile_groups(pd.Series(vals, index=codes, dtype=float))
        # 六个并列值平均秩 3.5 → ceil(3.5×5/10)=2；2→秩7→4；3→秩8→4；4→秩9→5；5→秩10→5
        assert g.tolist() == [2] * 6 + [4, 4, 5, 5]
        rets = pd.DataFrame([dict(zip(codes, [0.01] * 10))], index=[pd.Timestamp("2016-01-29")])
        ret, cnt, det, _gs = ft.quantile_returns(_long("2016-01-29", dict(zip(codes, vals))), "f", rets)
        # R9：任一组为空 → 整期不可用，五组全部 NaN（不是 0），并写明原因
        assert ret.iloc[0].isna().all() and det["status"].iloc[0] == "empty_group"
        assert cnt.iloc[0].tolist() == [0] * 5
        assert _gs["n_total"].tolist() == [0, 6, 0, 2, 2] and not _gs["usable"].any()

    def test_uneven_sizes_differ_by_at_most_one(self):
        g = ft.quantile_groups(pd.Series(np.arange(13.0), index=C[:13]))
        sizes = g.value_counts().sort_index()
        assert sizes.sum() == 13 and sizes.max() - sizes.min() <= 1

    def test_missing_returns_and_all_missing_group(self):
        codes = C[:10]
        rets = pd.Series([0.01 * k for k in range(1, 11)], index=codes)
        rets.iloc[0] = np.nan                                      # 第 1 组少一只
        rets.iloc[8:] = np.nan                                     # 第 5 组全部缺失
        ret, cnt, _, _gs = ft.quantile_returns(_long("2016-01-29", dict(zip(codes, range(1, 11)))), "f",
                                          pd.DataFrame([rets], index=[pd.Timestamp("2016-01-29")]))
        assert ret.iloc[0][1] == pytest.approx(0.02) and cnt.iloc[0][1] == 1
        assert np.isnan(ret.iloc[0][5]) and cnt.iloc[0][5] == 0      # R10：只有这一组 NaN
        assert ret.iloc[0][[2, 3, 4]].notna().all()
        gs = _gs.set_index("group")
        assert gs.loc[1, ["n_total", "n_valid"]].tolist() == [2, 1] and gs.loc[1, "coverage"] == pytest.approx(0.5)
        assert gs.loc[5, ["n_total", "n_valid", "coverage"]].tolist() == [2, 0, 0.0] and gs["usable"].all()

    def test_insufficient_and_date_alignment(self):
        lf = pd.concat([_long("2016-01-29", dict(zip(C[:3], [1.0, 2.0, 3.0]))),
                        _long("2016-02-29", dict(zip(C[:10], range(10))))])
        rets = pd.DataFrame([dict(zip(C[:10], [0.01] * 10))],
                            index=[pd.Timestamp("2016-01-29")])    # 收益表里没有 2 月
        rets.loc[pd.Timestamp("2016-03-31")] = 0.02                # 收益表多出的日期被忽略
        ret, cnt, det, _gs = ft.quantile_returns(lf, "f", rets)
        assert det.loc[pd.Timestamp("2016-01-29"), "status"] == "insufficient"
        assert det.loc[pd.Timestamp("2016-02-29"), "status"] == "no_return_row"
        assert ret.isna().all().all() and list(ret.index) == list(pd.to_datetime(["2016-01-29", "2016-02-29"]))

    def test_duplicate_code_raises(self):
        lf = pd.concat([_long("2016-01-29", {"sh.600000": 1.0}), _long("2016-01-29", {"sh.600000": 2.0})])
        with pytest.raises(ValueError, match="重复"):
            ft.quantile_returns(lf, "f", pd.DataFrame(index=[pd.Timestamp("2016-01-29")]))


# =============================================================================
# 6. 未来收益标签、成熟时点、防未来函数
# =============================================================================
def _small_market(seed=7, n_codes=25):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-01", "2016-08-31")
    rebal = pd.DatetimeIndex(pd.Series(cal).groupby(cal.to_period("M")).max().to_numpy())
    codes = [f"sh.6{i:05d}" for i in range(n_codes)]
    px = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(cal), n_codes)), axis=0)) * 10,
                      index=cal, columns=codes)
    fac = pd.DataFrame([(u, c, rng.normal()) for u in rebal for c in codes], columns=["date", "code", "f"])
    return cal, rebal, px, fac


class TestHoldingAndMaturity:
    def test_demo_holding_returns_hand(self):
        cal, rebal, px, _ = _small_market()
        hr, sched = demo_holding_returns(px, rebal, cal)
        u0 = rebal[0]                                              # 2016-01-29（周五）
        assert sched.loc[u0, "entry_date"] == pd.Timestamp("2016-02-01")
        assert sched.loc[u0, "exit_date"] == pd.Timestamp("2016-03-01")   # 2/29 调仓日的下一交易日
        c = px.columns[0]
        assert hr.loc[u0, c] == pytest.approx(px.loc["2016-03-01", c] / px.loc["2016-02-01", c] - 1)
        assert hr.loc[rebal[-1]].isna().all()                      # 最后一期没有完整持有期

    def test_suspended_entry_gives_nan(self):
        cal, rebal, px, _ = _small_market()
        px = px.copy()
        px.loc["2016-02-01", px.columns[1]] = np.nan               # 进入日停牌
        hr, _ = demo_holding_returns(px, rebal, cal)
        assert np.isnan(hr.loc[rebal[0], px.columns[1]])

    def test_mature_date_not_before_exit(self):
        cal, rebal, px, _ = _small_market()
        _, sched = demo_holding_returns(px, rebal, cal)
        m = ft.mature_dates(rebal, cal)
        both = sched.join(m)
        ok = both.dropna()
        assert (ok["mature_date"] >= ok["exit_date"]).all()
        assert (ok["mature_date"] > ok.index).all()
        assert pd.isna(m.iloc[-1])
        spec = legacy_next_rebalance_mature_dates(rebal)  # 定稿 1.4 的现行文字
        cmp = pd.concat([spec.rename("spec"), sched["exit_date"]], axis=1).dropna()
        assert len(cmp) > 0 and (cmp["spec"] < cmp["exit_date"]).all()   # 现行文字早于实际退出

    def test_no_future_info_in_available_ic(self):
        """未来函数随机化：把 t 之后的价格全部打乱，t 日可用的 IC 必须完全不变。"""
        cal, rebal, px, fac = _small_market()
        t = rebal[4]
        hr, _ = demo_holding_returns(px, rebal, cal)
        ic_a = ft.ic_series(fac, hr, mature=ft.mature_dates(rebal, cal), min_obs=10)

        px2 = px.copy()
        after = px2.index > t
        px2.loc[after] = px2.loc[after].to_numpy() * np.random.default_rng(99).uniform(0.5, 1.5, px2.loc[after].shape)
        hr2, _ = demo_holding_returns(px2, rebal, cal)
        ic_b = ft.ic_series(fac, hr2, mature=ft.mature_dates(rebal, cal), min_obs=10)

        a = ft.available_ic(ic_a, t).set_index(["date", "factor"])["rank_ic"]
        b = ft.available_ic(ic_b, t).set_index(["date", "factor"])["rank_ic"]
        assert len(a) > 0
        pd.testing.assert_series_equal(a, b)

        # 对照：按定稿现行文字（mature = 下一个调仓日），t 日可用的 IC 会被 t 之后的价格改变
        a2 = ft.available_ic(ic_a.assign(mature_date=ic_a["date"].map(legacy_next_rebalance_mature_dates(rebal))), t)
        b2 = ft.available_ic(ic_b.assign(mature_date=ic_b["date"].map(legacy_next_rebalance_mature_dates(rebal))), t)
        assert not np.allclose(a2["rank_ic"].to_numpy(), b2["rank_ic"].to_numpy())

    def test_mature_date_rules_r1(self):
        """R1：mature_date = 下一个调仓日之后的下一交易日；超出日历为 NaT；旧的 rule 参数已删除。"""
        cal = pd.DatetimeIndex(["2016-01-28", "2016-01-29", "2016-02-01", "2016-02-26", "2016-02-29",
                                "2016-03-01", "2016-03-31"])
        rebal = pd.DatetimeIndex(["2016-01-29", "2016-02-29", "2016-03-31"])
        m = ft.mature_dates(rebal, cal)
        assert m.loc["2016-01-29"] == pd.Timestamp("2016-03-01")   # 2/29 的下一交易日
        assert pd.isna(m.loc["2016-02-29"])                        # 3/31 之后日历里没有交易日 → NaT
        assert pd.isna(m.loc["2016-03-31"])                        # 最后一期
        with pytest.raises(TypeError):
            ft.mature_dates(rebal, cal, rule="next_rebalance")
        assert not hasattr(ft, "demo_holding_returns")              # R3：演示收益函数不在正式模块里

    def test_last_period_status(self):
        cal, rebal, px, fac = _small_market()
        hr, _ = demo_holding_returns(px, rebal, cal)
        ic = ft.ic_series(fac, hr, mature=ft.mature_dates(rebal, cal), min_obs=10)
        last = ic[ic["date"] == rebal[-1]]
        assert last["rank_ic"].isna().all() and (last["status"] == "return_all_missing").all()

    def test_ic_parquet_columns_and_roundtrip(self, tmp_path):
        cal, rebal, px, fac = _small_market()
        hr, _ = demo_holding_returns(px, rebal, cal)
        out = ft.to_ic_parquet_frame(ft.ic_series(fac, hr, mature=ft.mature_dates(rebal, cal), min_obs=10))
        assert list(out.columns) == ["date", "factor", "rank_ic", "mature_date"]
        dup = pd.concat([ft.ic_series(fac, hr, min_obs=10)] * 2)               # R12：(date, factor) 重复
        with pytest.raises(ValueError, match="date, factor"):
            ft.to_ic_parquet_frame(dup)
        pytest.importorskip("pyarrow")
        p = tmp_path / "ic.parquet"
        out.to_parquet(p, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(p), out, check_dtype=False)


def test_no_warnings_on_normal_path():
    """正常数据上全流程不应产生任何 warning（有 warning 说明有边界情况没处理干净）。"""
    cal, rebal, px, fac = _small_market()
    mv = px * 1e8
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z, _ = ft.process_panel(fac, mv, None, {"f": 1})
        hr, _ = demo_holding_returns(px, rebal, cal)
        ft.ic_stats(ft.ic_series(z, hr, mature=ft.mature_dates(rebal, cal), min_obs=10))
        ft.quantile_returns(z, "f", hr)


def test_empty_industry_series_falls_back_to_size_only():
    """B 的 get_industry()：表存在但当天无行时返回空 Series → 只做市值中性化，不整天剔除。"""
    y, mv, _, _ = _neutral_case()
    r_empty, info = ft.neutralize(y, mv, pd.Series(dtype=object), return_info=True)
    r_none = ft.neutralize(y, mv, None)
    assert info["industry_fallback"] and info["n_params"] == 2
    pd.testing.assert_series_equal(r_empty, r_none)
    raw = pd.DataFrame({"x": y}, index=y.index)
    z, log = ft.process_cross_section(raw, mv, pd.Series(dtype=object), {"x": 1})
    assert z["x"].notna().all() and "只做市值中性化" in log.loc["x", "neutralize_status"]


def test_fill_log_per_stock_r8():
    """R8：逐股逐因子记录补缺方式（original / industry_median / overall_median / dropped），不进 factors_z。"""
    d = pd.Timestamp("2016-01-29")
    codes = [f"sh.6{i:05d}" for i in range(12)]
    a = [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, np.nan]
    b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    raw = pd.DataFrame({"date": d, "code": codes, "a": a, "b": b})
    ind = pd.DataFrame({"date": d, "code": codes[:11], "industry": ["银行"] * 3 + ["券商"] * 8})
    mv = pd.DataFrame([np.linspace(1e9, 5e9, 12)], index=[d], columns=codes)
    z, log, fill = ft.process_panel(raw, mv, ind, {"a": 1, "b": 1}, return_fill_log=True)
    f = fill.set_index(["code", "factor"])["fill_method"]
    assert f[(codes[1], "a")] == "industry_median"          # 银行有 1、3 → 中位数 2
    assert f[(codes[11], "a")] == "overall_median"          # 没有行业标签
    assert f[(codes[0], "a")] == "original" and (fill[fill["factor"] == "b"]["fill_method"] == "original").all()
    assert list(fill.columns) == ["date", "code", "factor", "fill_method", "final_valid", "kept"]
    assert list(z.columns) == ["date", "code", "a", "b"]    # 补缺记录不进 factors_z
    z2, _ = ft.process_panel(raw, mv, ind, {"a": 1, "b": 1})
    pd.testing.assert_frame_equal(z, z2)                    # 加日志不改结果


def test_fill_log_dropped_when_no_value_at_all():
    d = pd.Timestamp("2016-01-29")
    codes = [f"sh.6{i:05d}" for i in range(8)]
    raw = pd.DataFrame({"date": d, "code": codes, "a": [np.nan] * 8, "b": np.arange(8.0)})
    mv = pd.DataFrame([np.linspace(1e9, 5e9, 8)], index=[d], columns=codes)
    z, _, fill = ft.process_panel(raw, mv, None, {"a": 1, "b": 1}, do_neutralize=False, return_fill_log=True)
    assert z.empty
    fa = fill[fill["factor"] == "a"]
    assert (fa["fill_method"] == "dropped").all() and not fill["kept"].any()
