"""
factor_tools.py —— 选股层因子处理与单因子检验工具（成员 C，11/10–11/11 交付；11/14 按《接口统一稿 v1》修改）

对应资料
    · 分工定稿《沪深300大作业_接口约定与详细分工_定稿》第一部分 1.0、1.1、1.4、1.9、1.10
    · 策略方案 5.2（处理流水线）、5.3（单因子检验）
    · 《接口统一稿 v1》（2026-11-14，全组确认）R1、R3、R5、R6、R8–R12；与旧交接稿冲突时以统一稿为准

本模块只做计算，不读写文件，不联网。输入输出都是 pandas 对象：
    · 横截面 Series：index = 股票代码（sh.600000 格式），一个调仓日一条
    · 长表 DataFrame：至少含 date、code，(date, code) 不允许重复
    · 宽表 DataFrame：index = 日期（升序），columns = 股票代码
所有对齐一律按 index / 股票代码匹配，不依赖行的先后顺序。

统一的口径（全模块一致）
    · 【R9】标准差一律用样本标准差（ddof = 1），z-score 与 IC 的标准差相同口径
    · ±inf 一律先当作缺失（NaN）处理，函数不会输出 inf
    · 缺失一律 NaN，不用 0 代替；无法计算时返回 NaN 并在 info / status 里写明原因
    · 股票代码重复时直接报错（ValueError），不会悄悄去重

函数一览（签名见各函数）
    处理      mad_winsorize, fill_missing, zscore, neutralize,
              process_cross_section, process_panel, drop_incomplete
    检验      rank_ic, ic_series, ic_stats, to_ic_parquet_frame
    成熟时点  mature_dates, available_ic
    五分组    quantile_groups, quantile_returns, cumulative_returns
    取数      collect_inputs         ← 通过成员 B 的 loader.py 取齐选股层输入
              describe_coverage      ← 把 collect_inputs 的调仓日覆盖情况写成文字（R5）
    持有期收益  本模块不计算。【R3】正式结果只用 B 的 src/data/returns.py 中 get_holding_returns()；
              构造数据演示用的 demo_holding_returns 已移到 tests/support/demo_returns.py
"""

from __future__ import annotations

import math
import warnings
from typing import Iterable

import numpy as np
import pandas as pd

__all__ = [
    "MAD_SCALE", "MAD_N", "DDOF",
    "IC_MEAN_MIN", "ICIR_MIN", "T_MIN",
    "mad_winsorize", "fill_missing", "zscore", "neutralize",
    "process_cross_section", "process_panel", "drop_incomplete",
    "rank_ic", "ic_series", "ic_stats", "to_ic_parquet_frame",
    "mature_dates", "available_ic",
    "quantile_groups", "quantile_returns", "cumulative_returns",
    "collect_inputs", "describe_coverage", "UNIVERSE_GAP_KINDS", "GAP_KINDS",
]

# ---------------------------------------------------------------------------
# 常量（方案 5.2、5.3）
# ---------------------------------------------------------------------------
MAD_SCALE = 1.4826   # 把 MAD 换算成"相当于标准差"的系数
MAD_N = 3.0          # 中位数 ± 3 × 1.4826 × MAD
DDOF = 1             # 全模块统一的标准差自由度（样本标准差）

IC_MEAN_MIN = 0.02   # 入选门槛：|RankIC 均值| > 0.02
ICIR_MIN = 0.3       #           |ICIR| > 0.3
T_MIN = 2.0          #           |t| > 2


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _check_unique(index: pd.Index, what: str) -> None:
    """重复股票代码 / 重复日期直接报错，并列出前几个重复值。"""
    if not index.is_unique:
        dup = index[index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"{what} 存在重复索引，例如 {dup}。请先在上游去重，本模块不会自动去重。")


def _clean(x: pd.Series, what: str = "输入") -> pd.Series:
    """转成 float Series、检查代码唯一、把 ±inf 变成 NaN。"""
    if not isinstance(x, pd.Series):
        raise TypeError(f"{what} 需要是 pandas Series（index = 股票代码），收到 {type(x).__name__}")
    _check_unique(x.index, what)
    out = pd.to_numeric(x, errors="coerce").astype(float)
    return out.where(np.isfinite(out))


# ---------------------------------------------------------------------------
# 第 1 步：MAD 去极值
# ---------------------------------------------------------------------------
def mad_winsorize(x: pd.Series, n: float = MAD_N, return_info: bool = False):
    """MAD 去极值：把超出 [中位数 − n·1.4826·MAD, 中位数 + n·1.4826·MAD] 的值截到边界。

    参数
        x            一个调仓日的横截面因子值，index = 股票代码
        n            倍数，默认 3（方案 5.2）
        return_info  True 时额外返回一个 dict，记录中位数、MAD、上下界、截尾个数、状态

    返回
        与 x 同 index 的 Series；原来缺失（含 ±inf）的位置仍为 NaN

    边界规则（status）
        "ok"        正常截尾
        "empty"     没有任何有效值：原样返回全 NaN，不造数
        "mad_zero"  MAD = 0（一半以上取值相同）：无法定义"偏离多少算极端"，原样返回，
                    不做截尾。这种情况在真实数据里很少见，出现时应人工看一下该因子
    """
    s = _clean(x, "mad_winsorize 的输入")
    valid = s.dropna()
    info = {"n_valid": int(valid.size), "n_nonfinite_or_nan": int(s.isna().sum()),
            "median": np.nan, "mad": np.nan, "lower": np.nan, "upper": np.nan,
            "n_clipped_low": 0, "n_clipped_high": 0, "status": "ok"}
    if valid.empty:
        info["status"] = "empty"
        return (s, info) if return_info else s
    med = float(valid.median())
    mad = float((valid - med).abs().median())
    info.update(median=med, mad=mad)
    if mad == 0:
        info["status"] = "mad_zero"
        return (s, info) if return_info else s
    lower, upper = med - n * MAD_SCALE * mad, med + n * MAD_SCALE * mad
    info.update(lower=lower, upper=upper,
                n_clipped_low=int((valid < lower).sum()),
                n_clipped_high=int((valid > upper).sum()))
    out = s.clip(lower=lower, upper=upper)   # NaN 原样保留
    return (out, info) if return_info else out


# ---------------------------------------------------------------------------
# 第 2 步：补缺失
# ---------------------------------------------------------------------------
def fill_missing(x: pd.Series, industry: pd.Series | None = None, return_info: bool = False):
    """缺失值处理：先用同行业中位数，再用全体中位数；都没有就保留 NaN。

    参数
        x         横截面因子值，index = 股票代码
        industry  同一天的行业，index = 股票代码；None 表示拿不到历史行业
                  （接口 1.1.1：industry.parquet 不存在时 get_industry 返回 None）

    规则
        1. 行业中位数只用该行业里**原本就有值**的股票计算
        2. 行业里全部缺失、股票本身没有行业、或 industry 为 None → 用全体中位数
           （全体中位数也只用原始有效值计算，不受第 1 步补进去的值影响）
        3. 当天没有任何有效值 → 保留 NaN，info["n_still_missing"] 记录个数
    【R8】info["method"]：逐股的补缺方式，取值
        original（原本有值）/ industry_median / overall_median / missing（仍缺失，后续由调用方剔除）
    """
    s = _clean(x, "fill_missing 的输入")
    out = s.copy()
    n_missing = int(s.isna().sum())
    overall_median = s.median()            # 只用原始有效值；全缺失时为 NaN
    method = pd.Series("original", index=s.index, dtype=object)
    method[s.isna()] = "missing"
    n_ind = 0
    if industry is not None:
        _check_unique(industry.index, "fill_missing 的 industry")
        ind = industry.reindex(s.index)
        group_median = s.groupby(ind).transform("median")   # 行业缺失的股票得到 NaN
        before = out.isna().sum()
        hit = out.isna() & group_median.notna()
        out = out.fillna(group_median)
        method[hit] = "industry_median"
        n_ind = int(before - out.isna().sum())
    before = out.isna().sum()
    hit = out.isna() & pd.notna(overall_median)
    out = out.fillna(overall_median)
    method[hit] = "overall_median"
    n_all = int(before - out.isna().sum())
    info = {"n_missing": n_missing, "n_filled_industry": n_ind, "n_filled_overall": n_all,
            "n_still_missing": int(out.isna().sum()), "used_industry": industry is not None,
            "method": method}
    return (out, info) if return_info else out


# ---------------------------------------------------------------------------
# 第 3 步：标准化
# ---------------------------------------------------------------------------
def zscore(x: pd.Series, ddof: int = DDOF, min_valid: int = 3, return_info: bool = False):
    """横截面 z-score：z = (x − 均值) ÷ 标准差，标准差用 ddof（默认 1，样本标准差）。

    边界规则（status）
        "ok"            正常
        "insufficient"  有效值少于 min_valid 个：全部返回 NaN（样本太少，均值和标准差不可信）
        "constant"      有效值全部相同（标准差 = 0）：有效位置返回 0.0，缺失位置仍为 NaN。
                        理由：所有股票在这个因子上一样，z = 0 表示"不偏不倚"，
                        合成总分时该因子对排名没有影响；返回 NaN 会把整天的股票都剔掉
    """
    s = _clean(x, "zscore 的输入")
    valid = s.dropna()
    info = {"n_valid": int(valid.size), "mean": np.nan, "std": np.nan, "ddof": ddof, "status": "ok"}
    if valid.size < min_valid:
        info["status"] = "insufficient"
        out = pd.Series(np.nan, index=s.index, dtype=float)
        return (out, info) if return_info else out
    mean, std = float(valid.mean()), float(valid.std(ddof=ddof))
    info.update(mean=mean, std=std)
    if not np.isfinite(std) or std == 0:
        info["status"] = "constant"
        out = s.where(s.isna(), 0.0)
        return (out, info) if return_info else out
    out = (s - mean) / std
    return (out, info) if return_info else out


# ---------------------------------------------------------------------------
# 第 4 步：中性化
# ---------------------------------------------------------------------------
def neutralize(
    x: pd.Series,
    float_mv: pd.Series,
    industry: pd.Series | None = None,
    min_dof: int = 5,
    errors: str = "raise",
    return_info: bool = False,
):
    """对 [截距 + ln(流通市值) + 行业哑变量] 做横截面最小二乘回归，返回残差。

    参数
        x         因子值（通常已标准化），index = 股票代码
        float_mv  流通市值（元），index = 股票代码；≤ 0、缺失、inf 的股票视为无效
        industry  行业名称，index = 股票代码；None → 只对 ln(流通市值) 回归。
              传入的是空 Series 或当天所有股票都没有行业（B 的 get_industry() 在
              "表存在但该日无行"时返回空 Series）→ 同样只对市值回归，info["industry_fallback"] = True
        min_dof   残差自由度下限：有效样本数 − 参数个数 < min_dof 视为样本不足
        errors    "raise"（默认）：样本不足或设计矩阵秩不足时抛 ValueError
                  "nan"：返回全 NaN，并发出 warning，info["status"] 写明原因

    设计矩阵
        · 截距一列；ln(float_mv) 一列
        · 行业哑变量：对有效样本里出现的行业做 one-hot，**去掉按名称排序的第一个行业**作为
          参照组（被截距吸收），因此不会和截距完全共线。参照组写在 info["reference_industry"]
        · 股票的行业缺失：该股票不参与回归，结果为 NaN（不会被归入某个行业）

    返回值
        残差 Series（与 x 同 index）；不参与回归的股票为 NaN
        残差性质：与 ln(float_mv) 不相关，各行业内残差均值为 0（可用构造数据检查）
    """
    if errors not in ("raise", "nan"):
        raise ValueError('errors 只能是 "raise" 或 "nan"')
    s = _clean(x, "neutralize 的因子")
    mv = _clean(float_mv, "neutralize 的 float_mv").reindex(s.index)
    log_mv = np.log(mv.where(mv > 0))
    df = pd.DataFrame({"y": s, "log_mv": log_mv})
    industry_fallback = False
    if industry is not None and industry.reindex(s.index).notna().sum() == 0:
        # B 的 get_industry()：表存在但当天没有行时返回空 Series。整天没有可用行业时，
        # 按接口约定退回只做市值中性化，而不是把所有股票都当成"缺行业"剔掉
        industry, industry_fallback = None, True
    if industry is not None:
        _check_unique(industry.index, "neutralize 的 industry")
        df["industry"] = industry.reindex(s.index)
    valid = df.dropna()

    X = pd.DataFrame({"const": 1.0, "log_mv": valid["log_mv"]}, index=valid.index)
    ref = None
    if industry is not None and not valid.empty:
        cats = sorted(valid["industry"].astype(str).unique())
        ref = cats[0]
        for c in cats[1:]:
            X[f"ind_{c}"] = (valid["industry"].astype(str) == c).astype(float)

    n, p = X.shape
    info = {"n_valid": int(n), "n_params": int(p), "rank": None,
            "reference_industry": ref, "n_excluded": int(len(s) - n),
            "industry_fallback": industry_fallback, "status": "ok"}
    out = pd.Series(np.nan, index=s.index, dtype=float)

    def _fail(status: str, msg: str):
        info["status"] = status
        if errors == "raise":
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        return (out, info) if return_info else out

    if n - p < min_dof:
        return _fail("insufficient",
                     f"中性化样本不足：有效样本 {n}，参数 {p}，残差自由度 {n - p} < {min_dof}")
    Xv = X.to_numpy()
    rank = int(np.linalg.matrix_rank(Xv))
    info["rank"] = rank
    if rank < p:
        return _fail("rank_deficient",
                     f"中性化设计矩阵秩不足：秩 {rank} < 参数 {p}"
                     "（常见原因：ln(流通市值) 全部相同，或某行业哑变量与其他列完全共线）")
    beta, *_ = np.linalg.lstsq(Xv, valid["y"].to_numpy(), rcond=None)
    out.loc[valid.index] = valid["y"].to_numpy() - Xv @ beta
    info["coef"] = dict(zip(X.columns, beta))
    return (out, info) if return_info else out


# ---------------------------------------------------------------------------
# 一个调仓日的完整流水线
# ---------------------------------------------------------------------------
def process_cross_section(
    raw: pd.DataFrame,
    float_mv: pd.Series,
    industry: pd.Series | None,
    directions: dict[str, int],
    do_neutralize: bool = True,
    mad_n: float = MAD_N,
    min_dof: int = 5,
    errors: str = "raise",
    return_fill_log: bool = False,
):
    """一个调仓日、多个因子的完整处理（方案 5.2 第 1–5 步）：

        去极值 → 补缺失 → 标准化 → 中性化 → 再标准化 → 乘方向 d

    参数
        raw         index = 股票代码，columns = 因子名，未处理的原始值
        float_mv    同一天的流通市值
        industry    同一天的行业，或 None
        directions  每个因子的方向 {因子名: +1 或 −1}，**必须显式给出**。
                    在样本内 IC 检验完成之前，方向只是临时设定，不代表正式筛选结果
    返回
        (z, log)；return_fill_log=True 时 (z, log, fill)
        z     处理后的 DataFrame（越高越好），index、columns 与 raw 相同
        log   每个因子一行：各步骤的状态和计数，便于复核
        fill  【R8】index = 股票代码，columns = 因子，值 = 补缺方式（见 fill_missing）
    """
    _check_unique(raw.index, "process_cross_section 的 raw")
    missing = [c for c in raw.columns if c not in directions]
    if missing:
        raise ValueError(f"以下因子没有给出方向 d：{missing}")
    bad = {k: v for k, v in directions.items() if v not in (1, -1)}
    if bad:
        raise ValueError(f"方向只能是 +1 或 -1：{bad}")

    z = pd.DataFrame(index=raw.index)
    fill = pd.DataFrame(index=raw.index)
    logs = []
    for col in raw.columns:
        x, i1 = mad_winsorize(raw[col], n=mad_n, return_info=True)
        x, i2 = fill_missing(x, industry, return_info=True)
        fill[col] = i2["method"]
        x, i3 = zscore(x, return_info=True)
        i4 = {"status": "skipped", "n_excluded": 0}
        if do_neutralize:
            x, i4 = neutralize(x, float_mv, industry, min_dof=min_dof, errors=errors, return_info=True)
        x, i5 = zscore(x, return_info=True)
        if i4.get("industry_fallback"):
            i4 = {**i4, "status": i4["status"] + "（行业为空，只做市值中性化）"}
        z[col] = x * directions[col]
        logs.append({
            "factor": col, "direction": directions[col],
            "winsor_status": i1["status"], "n_clipped": i1["n_clipped_low"] + i1["n_clipped_high"],
            "n_filled_industry": i2["n_filled_industry"], "n_filled_overall": i2["n_filled_overall"],
            "n_still_missing": i2["n_still_missing"],
            "zscore_status": i3["status"], "neutralize_status": i4["status"],
            "n_excluded_neutralize": i4.get("n_excluded", 0), "rezscore_status": i5["status"],
            "n_final_valid": int(z[col].notna().sum()),
        })
    log = pd.DataFrame(logs).set_index("factor")
    return (z, log, fill) if return_fill_log else (z, log)


def drop_incomplete(z: pd.DataFrame, required: Iterable[str] | None = None) -> pd.DataFrame:
    """方案 3.3 第 5 步：剔除"必需因子在处理后仍缺失"的股票（接口 1.1.1：由选股层做）。"""
    cols = list(required) if required is not None else list(z.columns)
    return z.dropna(subset=cols)


def process_panel(
    factors_raw: pd.DataFrame,
    float_mv_wide: pd.DataFrame,
    industry_long: pd.DataFrame | None,
    directions: dict[str, int],
    do_neutralize: bool = True,
    drop_missing: bool = True,
    errors: str = "nan",
    return_fill_log: bool = False,
):
    """对 factors_raw 长表逐个调仓日处理，返回 (factors_z 长表, 处理日志)。

    factors_raw    长表：date、code、各因子列；(date, code) 不得重复
    float_mv_wide  宽表：index = 交易日，columns = 代码（get_panel("float_mv")）
    industry_long  长表：date、code、industry；拿不到历史行业时传 None
    errors         逐日处理时默认 "nan"：某天样本不足只让这一天为空并记日志，不中断全程
    返回
        factors_z  长表：date、code、各因子，按 (date, code) 排序
        log        每个 (date, factor) 一行的处理日志；industry_used = 当天是否有行业可用
                   （industry_long 当天没有行时，当天只做市值中性化）
        fill_log   return_fill_log=True 时第三个返回值。【R8】逐股逐因子一行：
                   date、code、factor、fill_method、final_valid、kept
                     fill_method  original / industry_median / overall_median / dropped
                                  （dropped = 补缺后仍缺失，按 R8 剔除；drop_missing=False 时记 missing）
                     final_valid  该因子处理完是否有值（中性化缺市值等也会导致无值）
                     kept         这只股票当天是否留在 factors_z 里
                   只作为处理日志，**不写进 factors_z.parquet**
    """
    for c in ("date", "code"):
        if c not in factors_raw.columns:
            raise ValueError(f"factors_raw 缺少列 {c}")
    key = pd.MultiIndex.from_frame(factors_raw[["date", "code"]])
    _check_unique(key, "factors_raw 的 (date, code)")
    cols = [c for c in factors_raw.columns if c not in ("date", "code")]

    pieces, logs, fills = [], [], []
    for date, day in factors_raw.groupby("date", sort=True):
        raw = day.set_index("code")[cols]
        mv = float_mv_wide.loc[date] if date in float_mv_wide.index else pd.Series(np.nan, index=raw.index)
        ind = None
        if industry_long is not None:
            d = industry_long[industry_long["date"] == date]
            ind = d.set_index("code")["industry"] if len(d) else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # 原因已写进日志
            z, log, fill = process_cross_section(raw, mv, ind, directions, do_neutralize=do_neutralize,
                                                 errors=errors, return_fill_log=True)
        final_valid = z.notna()
        if drop_missing:
            z = drop_incomplete(z, cols)
        if return_fill_log:
            f = fill.replace("missing", "dropped") if drop_missing else fill
            long = f.rename_axis("code").reset_index().melt(id_vars="code", var_name="factor",
                                                             value_name="fill_method")
            fv = final_valid.rename_axis("code").reset_index().melt(id_vars="code", var_name="factor",
                                                                     value_name="final_valid")
            long = long.merge(fv, on=["code", "factor"])
            long["kept"] = long["code"].isin(z.index)
            long.insert(0, "date", date)
            fills.append(long)
        z = z.rename_axis("code").reset_index()
        z.insert(0, "date", date)
        pieces.append(z)
        logs.append(log.reset_index().assign(date=date, industry_used=ind is not None and len(ind) > 0))
    fill_cols = ["date", "code", "factor", "fill_method", "final_valid", "kept"]
    if not pieces:
        empty = (pd.DataFrame(columns=["date", "code", *cols]), pd.DataFrame())
        return (*empty, pd.DataFrame(columns=fill_cols)) if return_fill_log else empty
    out = pd.concat(pieces, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    log = pd.concat(logs, ignore_index=True)
    log = log[["date"] + [c for c in log.columns if c != "date"]]
    if not return_fill_log:
        return out, log
    fill_log = (pd.concat(fills, ignore_index=True)[fill_cols]
                .sort_values(["date", "code", "factor"]).reset_index(drop=True))
    return out, log, fill_log


# ---------------------------------------------------------------------------
# RankIC
# ---------------------------------------------------------------------------
def rank_ic(factor: pd.Series, fwd_ret: pd.Series, min_obs: int = 20, return_info: bool = False):
    """一个调仓日的 RankIC = 因子值与持有期收益的 Spearman 秩相关系数。

    计算方式：两边按股票代码对齐 → 只保留两边都有限的配对 →
             各自做平均秩（并列值取平均名次）→ 对两列秩算 Pearson 相关。
             这正是 Spearman 相关的标准定义，并列值处理与 scipy.stats.spearmanr 一致。

    边界规则（status），无法计算时返回 NaN，不报错（逐日循环不会中断）
        "ok"            正常
        "insufficient"  有效配对少于 min_obs 个
        "constant"      因子或收益在有效配对里完全相同，秩相关无定义
    报错
        任一输入股票代码重复 → ValueError
    """
    f = _clean(factor, "rank_ic 的因子")
    r = _clean(fwd_ret, "rank_ic 的收益")
    pair = pd.concat([f.rename("f"), r.rename("r")], axis=1, join="inner").dropna()
    info = {"n_pairs": int(len(pair)), "status": "ok"}
    if len(pair) < min_obs:
        info["status"] = "insufficient"
        return (np.nan, info) if return_info else np.nan
    if pair["f"].nunique() < 2 or pair["r"].nunique() < 2:
        info["status"] = "constant"
        return (np.nan, info) if return_info else np.nan
    rf = pair["f"].rank(method="average")
    rr = pair["r"].rank(method="average")
    ic = float(np.corrcoef(rf.to_numpy(), rr.to_numpy())[0, 1])
    return (ic, info) if return_info else ic


def ic_series(
    factors_long: pd.DataFrame,
    holding_returns: pd.DataFrame,
    factors: Iterable[str] | None = None,
    mature: pd.Series | None = None,
    min_obs: int = 20,
) -> pd.DataFrame:
    """所有调仓日 × 所有因子的 RankIC（检验专用）。

    factors_long     长表：date、code、各因子（通常是 factors_z）
    holding_returns  宽表：index = 调仓日 t，columns = 代码，值 = t 的持有期收益
                     【R3】正式结果只能来自 B 的 src/data/returns.py 中 get_holding_returns()
    mature           mature_dates() 的结果（R1）；给出时写入 mature_date 列。正式流程必须给出
    返回长表：date、factor、rank_ic、n_pairs、status、mature_date
        status 额外取值 "no_return_row"：收益表里没有这个日期
                        "return_all_missing"：有这一行但全部缺失（例如最后一期、退出日超出日历）
    写 ic.parquet 前用 to_ic_parquet_frame() 只保留接口规定的 4 列。
    """
    key = pd.MultiIndex.from_frame(factors_long[["date", "code"]])
    _check_unique(key, "factors_long 的 (date, code)")
    _check_unique(holding_returns.index, "holding_returns 的日期")
    cols = list(factors) if factors is not None else [c for c in factors_long.columns if c not in ("date", "code")]
    rows = []
    for date, day in factors_long.groupby("date", sort=True):
        day = day.set_index("code")
        has_row = date in holding_returns.index
        ret = holding_returns.loc[date] if has_row else None
        no_ret = (not has_row) or (not np.isfinite(pd.to_numeric(ret, errors="coerce")).any())
        for c in cols:
            if no_ret:
                ic, inf = np.nan, {"n_pairs": 0,
                                   "status": "no_return_row" if not has_row else "return_all_missing"}
            else:
                ic, inf = rank_ic(day[c], ret, min_obs=min_obs, return_info=True)
            rows.append({"date": date, "factor": c, "rank_ic": ic, "n_pairs": inf["n_pairs"],
                         "status": inf["status"],
                         "mature_date": mature.get(date, pd.NaT) if mature is not None else pd.NaT})
    out = pd.DataFrame(rows, columns=["date", "factor", "rank_ic", "n_pairs", "status", "mature_date"])
    return out.sort_values(["date", "factor"]).reset_index(drop=True)


def to_ic_parquet_frame(ic: pd.DataFrame) -> pd.DataFrame:
    """只保留接口 1.4 规定的 ic.parquet 列：date、factor、rank_ic、mature_date。

    【R12】唯一键 = (date, factor)，按 (date, factor) 排序；重复 → ValueError。
    【R1】mature_date 必须按 mature_dates() 填写（ic_series(..., mature=mature_dates(...))）。
    """
    out = ic[["date", "factor", "rank_ic", "mature_date"]].copy()
    _check_unique(pd.MultiIndex.from_frame(out[["date", "factor"]]), "ic.parquet 的 (date, factor)")
    return out.sort_values(["date", "factor"]).reset_index(drop=True)


def ic_stats(
    ic: pd.DataFrame | pd.Series,
    start=None,
    end=None,
    min_periods: int = 2,
    ddof: int = DDOF,
) -> pd.DataFrame:
    """把 RankIC 时间序列汇总成"因子检验表"。

    输入
        ic          ic_series() 的长表（含 date、factor、rank_ic），或单个因子的 Series（index = 日期）
        start, end  统计区间。**确定方向、筛选因子时只能传样本内 2016-01-01 ~ 2021-12-31**
    输出（每个因子一行）
        n          有效月份数 T（rank_ic 非 NaN 的期数）
        ic_mean    均值
        ic_std     标准差（ddof = 1）
        icir       ICIR = 均值 ÷ 标准差
        t_stat     t = 均值 ÷ (标准差 ÷ √T)
        pos_ratio  IC > 0 的期数占比
        direction_hint  均值的符号（+1 / −1 / 0）。只是提示，样本内正式检验前不能当作定稿方向
        passes     是否同时满足 |均值| > 0.02、|ICIR| > 0.3、|t| > 2
        note       NaN 的原因：有效月份 < min_periods，或标准差为 0
    """
    if isinstance(ic, pd.Series):
        df = pd.DataFrame({"date": ic.index, "factor": ic.name or "factor", "rank_ic": ic.to_numpy()})
    else:
        df = ic[["date", "factor", "rank_ic"]].copy()
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    df = df[np.isfinite(pd.to_numeric(df["rank_ic"], errors="coerce"))]

    rows = []
    for f, g in df.groupby("factor", sort=False):
        v = g["rank_ic"].astype(float)
        n = int(v.size)
        mean = float(v.mean()) if n else np.nan
        std = float(v.std(ddof=ddof)) if n > ddof else np.nan
        note = ""
        icir = t = np.nan
        if n < min_periods:
            note = f"有效月份 {n} < {min_periods}，标准差、ICIR、t 无定义"
        elif not np.isfinite(std) or std == 0:
            note = "IC 标准差为 0，ICIR 与 t 无定义"
        else:
            icir = mean / std
            t = mean / (std / math.sqrt(n))
        passes = bool(np.isfinite(icir) and abs(mean) > IC_MEAN_MIN and abs(icir) > ICIR_MIN and abs(t) > T_MIN)
        rows.append({"factor": f, "n": n, "ic_mean": mean, "ic_std": std, "icir": icir, "t_stat": t,
                     "pos_ratio": float((v > 0).mean()) if n else np.nan,
                     "direction_hint": int(np.sign(mean)) if np.isfinite(mean) else 0,
                     "passes": passes, "note": note})
    cols = ["n", "ic_mean", "ic_std", "icir", "t_stat", "pos_ratio", "direction_hint", "passes", "note"]
    if not rows:
        return pd.DataFrame(columns=cols).rename_axis("factor")
    return pd.DataFrame(rows).set_index("factor")[cols]


# ---------------------------------------------------------------------------
# IC 的成熟时点（防未来函数）
# ---------------------------------------------------------------------------
def mature_dates(rebalance_dates: Iterable, calendar: Iterable) -> pd.Series:
    """【统一稿 R1】每个调仓日 t_k 的 IC 从哪一天起可以使用（mature_date）。

    持有期（R1、交接稿 §1.1.4）：t_k 之后的下一交易日开盘买入，
    t_{k+1} 之后的下一交易日开盘卖出。这条 IC 要等卖出开盘价出现后才算得出，所以
        mature_date = t_{k+1} 之后的下一个交易日（实际退出日），不是 t_{k+1}。
    配合 available_ic()：决策日 u 只能使用 mature_date ≤ u 的 IC。

    最后一个调仓日没有下一期 → NaT；退出日超出交易日历 → NaT（R1：该条 IC 不得使用）。

    11/14 修改：删除了旧的 rule="next_rebalance"（交接稿 §1.4 原写法，会多看一个隔夜），
    正式流程只有这一种规则。泄漏对照演示改由 tests/support/demo_returns.py 提供，仅用于测试和构造数据演示。
    """
    rebal = pd.DatetimeIndex(rebalance_dates).sort_values()
    cal = pd.DatetimeIndex(calendar).sort_values()
    _check_unique(rebal, "调仓日")
    out = {}
    for i, u in enumerate(rebal):
        if i + 1 >= len(rebal):
            out[u] = pd.NaT
            continue
        pos = cal.searchsorted(rebal[i + 1], side="right")    # 下一个调仓日之后的第一个交易日
        out[u] = cal[pos] if pos < len(cal) else pd.NaT
    return pd.Series(out, name="mature_date", dtype="datetime64[ns]")


def available_ic(ic: pd.DataFrame, t) -> pd.DataFrame:
    """【R1】在决策日 t（调仓日收盘）可以使用的 IC：mature_date ≤ t 且 rank_ic 有值；mature_date 为 NaT 的不可用。"""
    t = pd.Timestamp(t)
    m = ic["mature_date"].notna() & (ic["mature_date"] <= t) & ic["rank_ic"].notna()
    return ic[m]


# ---------------------------------------------------------------------------
# 五分组
# ---------------------------------------------------------------------------
def quantile_groups(factor: pd.Series, n_groups: int = 5, min_obs: int | None = None,
                    return_info: bool = False):
    """把一个调仓日的股票按因子值分成 n_groups 组。第 1 组 = 因子值最低，第 n 组 = 最高。

    分组规则（不依赖行顺序，结果可复核）
        · 只对因子值有限的股票分组；缺失的股票组号为 NaN
        · 先算平均秩 r（并列值得到相同的平均名次），组号 = ceil(r × n_groups ÷ N)
          → 并列值一定在同一组，不会被随意拆开
          → 无并列时各组人数最多相差 1 个（N 不能被 n_groups 整除时）
          → 大量并列时可能出现空组；【R9】quantile_returns 遇到空组时整期不可用（全部组记 NaN）
        · 有效股票少于 min_obs（默认 = n_groups）→ 全部 NaN，status = "insufficient"
    """
    s = _clean(factor, "quantile_groups 的因子")
    min_obs = n_groups if min_obs is None else min_obs
    valid = s.dropna()
    info = {"n_valid": int(valid.size), "status": "ok"}
    groups = pd.Series(np.nan, index=s.index, dtype=float)
    if valid.size < min_obs:
        info["status"] = "insufficient"
        return (groups, info) if return_info else groups
    r = valid.rank(method="average")
    g = np.ceil(r * n_groups / valid.size).clip(1, n_groups)
    groups.loc[valid.index] = g
    return (groups, info) if return_info else groups


def quantile_returns(
    factors_long: pd.DataFrame,
    factor: str,
    holding_returns: pd.DataFrame,
    n_groups: int = 5,
    min_obs: int | None = None,
):
    """五分组检验：每个调仓日按因子分组，组内等权，计算各组持有期平均收益。

    "组内等权" = 组里每只有收益的股票权重相同，组收益就是这些股票收益的简单平均。

    处理规则
        · 分组只看因子值，**不看**未来收益是否缺失，避免用"之后有没有收益"这个未来信息决定分组
        · 【R10】组收益只用该组里收益有效的股票求平均，缺失收益不当 0；
          组里有股票但没有任何有效收益 → 只有这一组记 NaN（其余组照算）；不设覆盖率下限
        · 【R9】整期不可用（该期所有组都记 NaN，detail.status 写明原因）：
            insufficient        有效因子值少于 min_obs（默认 = n_groups）个
            empty_group         因并列等原因有某一组没有任何股票
            no_return_row       收益表里没有这个日期
            return_all_missing  当天收益全部缺失（例如最后一期、退出日超出日历）
    返回
        (ret, count, detail, group_stats)   ← 11/14 起多了第 4 项
        ret          宽表：index = 调仓日，columns = 1…n_groups，值 = 组平均收益
        count        同形状：每组参与求平均的股票数（= n_valid；整期不可用时为 0）
        detail       每个调仓日一行：n_valid_factor、n_with_return、status
        group_stats  【R10】长表，每个 (date, group) 一行：
                     n_total（该组按因子分到的股票数）、n_valid（其中有有效收益的）、
                     coverage = n_valid ÷ n_total（n_total 为 0 时 NaN）、usable（该期是否可用）
    """
    key = pd.MultiIndex.from_frame(factors_long[["date", "code"]])
    _check_unique(key, "factors_long 的 (date, code)")
    _check_unique(holding_returns.index, "holding_returns 的日期")
    cols = list(range(1, n_groups + 1))
    ret_rows, cnt_rows, det, stats = {}, {}, [], []
    for date, day in factors_long.groupby("date", sort=True):
        f = day.set_index("code")[factor]
        g, ginfo = quantile_groups(f, n_groups, min_obs, return_info=True)
        status = ginfo["status"]
        n_total = g.dropna().astype(int).value_counts().reindex(cols, fill_value=0)
        if status == "ok" and (n_total == 0).any():
            status = "empty_group"
        if date not in holding_returns.index:
            r = pd.Series(np.nan, index=g.index)
            if status == "ok":
                status = "no_return_row"
        else:
            r = _clean(holding_returns.loc[date], "holding_returns 当日").reindex(g.index)
        df = pd.DataFrame({"g": g, "r": r}).dropna()
        if status == "ok" and df.empty:
            status = "return_all_missing"
        n_valid = df.groupby("g")["r"].size().reindex(cols, fill_value=0).astype(int)
        if status != "ok":
            ret_rows[date] = pd.Series(np.nan, index=cols)
            cnt_rows[date] = pd.Series(0, index=cols)
        else:
            ret_rows[date] = df.groupby("g")["r"].mean().reindex(cols)    # 组内全无收益 → NaN
            cnt_rows[date] = n_valid
        det.append({"date": date, "n_valid_factor": ginfo["n_valid"],
                    "n_with_return": int(len(df)), "status": status})
        for k in cols:
            nt, nv = int(n_total[k]), int(n_valid[k])
            stats.append({"date": date, "group": k, "n_total": nt, "n_valid": nv,
                          "coverage": nv / nt if nt else np.nan, "usable": status == "ok"})
    ret = pd.DataFrame(ret_rows).T.reindex(columns=cols)
    cnt = pd.DataFrame(cnt_rows).T.reindex(columns=cols)
    ret.index.name = cnt.index.name = "date"
    ret.columns.name = cnt.columns.name = "group"
    group_stats = pd.DataFrame(stats, columns=["date", "group", "n_total", "n_valid", "coverage", "usable"])
    return ret, cnt, pd.DataFrame(det).set_index("date"), group_stats


def cumulative_returns(group_returns: pd.DataFrame, expected_dates=None, return_info: bool = False):
    """【统一稿 R11】各组累计净值，按"分段累计"计算。

    规则
        · 某期收益缺失（NaN）→ 该期累计净值为 NaN；**不当 0，也不跨过缺口继续连乘**
        · 缺口之后第一个有效期另起一段，新的一段从 1 开始累计：该段内 ∏(1 + r)
        · 开头缺失：从第一个有效期开始第 1 段；结尾缺失：结尾为 NaN，不另起段
        例：10%、缺失、10% → 1.10、NaN、1.10；段号 1、NaN、2

    参数
        group_returns   quantile_returns() 的组收益宽表（index = 调仓日，columns = 组号）
        expected_dates  应有的全部调仓日（例如 collect_inputs()["rebalance_dates"]）。
                        【R5】正式流程必须给出：上游被跳过、在收益表里整行消失的月份会补成 NaN 行，
                        从而显示为缺口；收益表里有但不在 expected_dates 中的日期 → ValueError
        return_info     True 时返回 (cum, info)

    info
        status   与 cum 同形状：ok（有值）/ missing（缺失）
        segment  与 cum 同形状：段号 1、2、…（缺失期为 NaN）
        summary  每组一行：first_valid、last_valid、n_periods、n_missing、n_leading_missing、
                 n_internal_missing（有效期之间的缺失，会造成分段）、n_trailing_missing、
                 n_segments、first_internal_gap、continuous（只有 1 段）

    与 11/12 及以前版本的区别（迁移说明见转交说明）
        旧版默认跨过缺口继续连乘（10%、缺失、10% → 1.10、NaN、1.21），状态还有 after_gap；
        11/14 起按 R11 分段，after_gap 不再出现。没有缺失时结果与旧版完全相同。
        R11 用于五分组累计净值；是否用于策略净值未定（统一稿 O3）。
    """
    if not isinstance(group_returns, pd.DataFrame):
        raise TypeError("group_returns 需要是 DataFrame（index = 调仓日，columns = 组号）")
    _check_unique(group_returns.index, "group_returns 的日期")
    r = group_returns
    if expected_dates is not None:
        exp = pd.DatetimeIndex(pd.to_datetime(list(expected_dates)))
        _check_unique(exp, "expected_dates")
        extra = r.index.difference(exp)
        if len(extra):
            raise ValueError(f"group_returns 里有 {len(extra)} 个日期不在 expected_dates 中，例如 "
                             f"{[str(pd.Timestamp(d).date()) for d in extra[:3]]}；请核对两边的调仓日")
        r = r.reindex(exp.sort_values())
        r.index.name = group_returns.index.name
    r = r.astype(float)
    miss = r.isna()
    started = (~miss).cummax()
    new_seg = (~miss) & (miss.shift(1, fill_value=True))      # 有值且上一期缺失（或是第一期）
    seg = new_seg.cumsum().where(~miss)                        # 段号；缺失期 NaN
    cum = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    for c in r.columns:
        g = np.log1p(r[c]).groupby(seg[c]).cumsum()              # 段内累计（缺失期不在任何段里）
        cum.loc[g.index, c] = np.exp(g)
    if not return_info:
        return cum

    status = pd.DataFrame(np.where(miss, "missing", "ok"), index=r.index, columns=r.columns)
    rows = []
    for c in r.columns:
        col = r[c]
        first, last = col.first_valid_index(), col.last_valid_index()
        n = len(col)
        if first is None:
            rows.append({"group": c, "first_valid": pd.NaT, "last_valid": pd.NaT, "n_periods": n,
                         "n_missing": n, "n_leading_missing": n, "n_internal_missing": 0,
                         "n_trailing_missing": 0, "n_segments": 0, "first_internal_gap": pd.NaT,
                         "continuous": False})
            continue
        inside = col.loc[first:last]
        gaps = inside.index[inside.isna()]
        n_seg = int(seg[c].max())
        rows.append({"group": c, "first_valid": first, "last_valid": last, "n_periods": n,
                     "n_missing": int(col.isna().sum()),
                     "n_leading_missing": int(col.loc[:first].isna().sum()),
                     "n_internal_missing": int(len(gaps)),
                     "n_trailing_missing": int(col.loc[last:].isna().sum()),
                     "n_segments": n_seg, "first_internal_gap": gaps[0] if len(gaps) else pd.NaT,
                     "continuous": n_seg == 1})
    summary = pd.DataFrame(rows).set_index("group")
    return cum, {"status": status, "segment": seg, "summary": summary}


# ---------------------------------------------------------------------------
# 从成员 B 的读取接口取选股层需要的输入
# ---------------------------------------------------------------------------
# 【统一稿 R6】只有两种情况算"数据缺口"：
GAP_KINDS = ("missing_snapshot", "incomplete_coverage")
# 过渡期（B 的 loader 还没有 DataGapError 时）：按 KeyError 报错文字的开头识别。
# 依据：B 11/11 loader.py 的 _codes()、get_universe()。过渡期内这两句开头不得修改（R6）。
UNIVERSE_GAP_KINDS = (
    ("No verified membership snapshot", "missing_snapshot"),      # 该调仓日没有核实过的成分快照
    ("Incomplete universe", "incomplete_coverage"),               # 覆盖清单标记该月不完整
)


def _loader_gap_class(loader):
    """B 的 loader 里定义的 DataGapError（R6）；还没有定义时返回 None（过渡期）。"""
    cls = getattr(loader, "DataGapError", None)
    return cls if isinstance(cls, type) and issubclass(cls, BaseException) else None


def _universe_gap_kind(exc: BaseException, gap_cls=None) -> str | None:
    """判断 exc 是不是 R6 定义的数据缺口；是则返回缺口种类，不是返回 None（调用方必须原样抛出）。

    · loader 有 DataGapError：**只认这个类型**。优先用它的 kind 属性；没有或不认识时再看报错开头；
      仍分不出种类时记 "data_gap"（它按约定一定是缺口，只是种类不明）。普通 KeyError 一律不是缺口
    · 过渡期（没有 DataGapError）：只认开头为 UNIVERSE_GAP_KINDS 的 KeyError
    """
    msg = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
    by_prefix = next((kind for prefix, kind in UNIVERSE_GAP_KINDS if msg.startswith(prefix)), None)
    if gap_cls is not None:
        if not isinstance(exc, gap_cls):
            return None
        kind = getattr(exc, "kind", None)
        return kind if kind in GAP_KINDS else (by_prefix or "data_gap")
    return by_prefix if isinstance(exc, KeyError) else None


def collect_inputs(loader, start=None, end=None, raw_fields: Iterable[str] = (), on_gap: str = "skip"):
    """用成员 B 的 src/data/loader.py（接口 1.1.3）一次取齐选股层需要的输入。

    参数
        loader      已导入的 B 的 loader 模块（只调用它的公开函数，不依赖具体路径）。
                    要读假数据时，在 `with loader.use_data_dir("data/fake"):` 里调用本函数
        start, end  调仓日范围（含边界）；None 表示日历的首尾
        raw_fields  需要在调仓日取出的 daily 字段（例如 "pe_ttm"），放进 raw 长表
        on_gap      某个调仓日遇到 R6 定义的数据缺口时怎么办：
                      "skip"（默认）：【R5】跳过该月并记录，研究和正式流程都用这个
                      "raise"：立即报错停止。**只用于调试，正式流程不得使用（R5）**

    返回 dict
        calendar         交易日（DatetimeIndex）
        rebalance_dates  调仓日（应有的全部调仓日，包括被跳过的）
        universe         长表 date、code（只含成功读取的调仓日）
        open_adj         宽表，整段日历（持有期收益需要用到 end 之后的退出日）
        float_mv         宽表，整段日历
        industry         长表 date、code、industry；industry.parquet 不存在时为 None
        raw              长表 date、code + raw_fields（调仓日 × 当期股票池）
        log              每个调仓日一行：n_universe、n_industry、status、skipped（跳过原因，未跳过为空字符串）
                         status：ok / missing_snapshot / incomplete_coverage（/ data_gap：DataGapError 未给种类）
        coverage         【R5】覆盖汇总，是报告覆盖情况的唯一来源：start、end、n_expected、n_loaded、
                         n_skipped、skipped（被跳过的 date、status、reason 表）、
                         complete（全部调仓日都读到才为 True）、
                         gap_detection（"DataGapError" 或 "message_prefix（R6 过渡期）"）。
                         用 describe_coverage() 打印

    错误处理（R6）
        · 数据缺口：B 的 loader 有 DataGapError 时按类型识别（优先用 kind）；过渡期按两句报错开头识别
        · 其他任何错误（ValueError、普通 KeyError、读文件失败、coverage.json 缺字段……）：原样抛出，
          并附注是哪个调仓日、如何复现，**不会**被当成缺月跳过
    """
    if on_gap not in ("skip", "raise"):
        raise ValueError(f'on_gap 只能是 "skip" 或 "raise"，收到 {on_gap!r}')
    cal = loader.get_calendar()
    s = cal[0] if start is None else start
    e = cal[-1] if end is None else end
    rebal = loader.get_rebalance_dates(s, e)
    open_adj = loader.get_panel("open_adj")
    float_mv = loader.get_panel("float_mv")
    fields = list(raw_fields)
    panels = {f: loader.get_panel(f) for f in fields}

    gap_cls = _loader_gap_class(loader)
    uni_rows, ind_rows, raw_rows, log = [], [], [], []
    has_industry_file = False
    for u in rebal:
        rec = {"date": u, "n_universe": 0, "n_industry": 0, "status": "ok", "skipped": ""}
        try:
            codes = list(loader.get_universe(u))
        except Exception as exc:
            kind = _universe_gap_kind(exc, gap_cls)
            if kind is None:
                exc.add_note(f"collect_inputs：读取调仓日 {u.date()} 的股票池时出现非预期错误"
                             f"（不是统一稿 R6 定义的数据缺口），已停止，没有跳过。复现："
                             f"with loader.use_data_dir(<数据目录>): loader.get_universe('{u.date()}')")
                raise
            if on_gap == "raise":
                exc.add_note(f"collect_inputs(on_gap='raise'，仅供调试)：调仓日 {u.date()} 数据缺口（{kind}），已停止")
                raise
            rec["status"] = kind
            rec["skipped"] = f"{type(exc).__name__}: {exc}"
            log.append(rec)
            continue
        rec["n_universe"] = len(codes)
        uni_rows += [(u, c) for c in codes]
        ind = loader.get_industry(u)
        if ind is not None:
            has_industry_file = True
            ind = ind.reindex(codes).dropna()
            rec["n_industry"] = int(len(ind))
            ind_rows += [(u, c, v) for c, v in ind.items()]
        if fields:
            day = pd.DataFrame({f: (panels[f].loc[u].reindex(codes) if u in panels[f].index
                                    else pd.Series(np.nan, index=codes)) for f in fields}, index=codes)
            day.insert(0, "date", u)
            raw_rows.append(day.rename_axis("code").reset_index())
        log.append(rec)

    universe = pd.DataFrame(uni_rows, columns=["date", "code"])
    industry = pd.DataFrame(ind_rows, columns=["date", "code", "industry"]) if has_industry_file else None
    if raw_rows:
        raw = pd.concat(raw_rows, ignore_index=True)[["date", "code", *fields]]
    else:
        raw = pd.DataFrame(columns=["date", "code", *fields])
    log_df = pd.DataFrame(log, columns=["date", "n_universe", "n_industry", "status", "skipped"])
    gaps = (log_df.loc[log_df["status"] != "ok", ["date", "status", "skipped"]]
            .rename(columns={"skipped": "reason"}).reset_index(drop=True))
    coverage = {
        "start": rebal[0] if len(rebal) else None,
        "end": rebal[-1] if len(rebal) else None,
        "n_expected": int(len(rebal)),
        "n_loaded": int((log_df["status"] == "ok").sum()),
        "n_skipped": int(len(gaps)),
        "skipped": gaps,
        "complete": bool(len(rebal) > 0 and len(gaps) == 0),
        "gap_detection": "DataGapError" if gap_cls is not None else "message_prefix（R6 过渡期）",
    }
    return {"calendar": cal, "rebalance_dates": rebal, "universe": universe,
            "open_adj": open_adj, "float_mv": float_mv, "industry": industry,
            "raw": raw.sort_values(["date", "code"]).reset_index(drop=True),
            "log": log_df, "coverage": coverage}


def describe_coverage(coverage: dict) -> str:
    """【R5】把 collect_inputs()["coverage"] 写成几行中文，供 Notebook、检验结果和报告直接使用。"""
    n_exp, n_ok, n_skip = coverage["n_expected"], coverage["n_loaded"], coverage["n_skipped"]
    if n_exp == 0:
        return "【注意】所选区间内没有调仓日，没有读取任何股票池"
    rng = f"{pd.Timestamp(coverage['start']).date()} ~ {pd.Timestamp(coverage['end']).date()}"
    lines = [f"调仓日 {rng}：应有 {n_exp} 个，实际读取 {n_ok} 个，跳过 {n_skip} 个"]
    if coverage["complete"]:
        lines.append("数据齐全：所有调仓日都读到了股票池")
    else:
        lines.append(f"【注意】数据不齐全：下列 {n_skip} 个调仓日没有股票池，后面的 IC、五分组都不含这些月份，"
                     "结果不是全区间")
        for _, row in coverage["skipped"].iterrows():
            lines.append(f"  {pd.Timestamp(row['date']).date()}  {row['status']}  {row['reason']}")
    return "\n".join(lines)
