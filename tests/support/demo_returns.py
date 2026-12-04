"""测试与构造数据演示专用（统一稿 R3）——不是正式代码，不得用于正式结果。

· demo_holding_returns：在 B 的 src/data/returns.py（get_holding_returns）之外自己算持有期收益，
  只允许用于构造数据的单元测试和 Notebook 第 1–11 节的构造数据演示。
· legacy_next_rebalance_mature_dates：交接稿 §1.4 原写法（mature_date = 下一个调仓日），
  已被 R1 取代，只用于"泄漏对照"演示和测试。
（11/14 起从 src/factors/factor_tools.py 移到这里。）
"""

from typing import Iterable

import numpy as np
import pandas as pd


def _check_unique(index: pd.Index, what: str) -> None:
    if index.has_duplicates:
        raise ValueError(f"{what} 有重复：{list(index[index.duplicated()][:5])}")


def legacy_next_rebalance_mature_dates(rebalance_dates: Iterable) -> pd.Series:
    """【已废弃的写法，仅供泄漏对照】mature_date = 下一个调仓日；最后一个调仓日为 NaT。"""
    rebal = pd.DatetimeIndex(rebalance_dates).sort_values()
    out = {u: (rebal[i + 1] if i + 1 < len(rebal) else pd.NaT) for i, u in enumerate(rebal)}
    return pd.Series(out, name="mature_date", dtype="datetime64[ns]")


def demo_holding_returns(
    open_adj: pd.DataFrame,
    rebalance_dates: Iterable,
    calendar: Iterable,
):
    """【仅供构造数据的测试与演示，R3：不得用于正式结果】

    按方案 5.3 的口径构造持有期收益标签：
        进入 = 调仓日 u 的下一交易日开盘（open_adj）
        退出 = 下一个调仓日的下一交易日开盘
        收益 = 退出价 ÷ 进入价 − 1
    最后一个调仓日没有完整持有期，整行 NaN；进入或退出价缺失（如停牌）→ 该股 NaN。

    这是**唯一看未来**的计算，只能用于 IC 和五分组检验，禁止进入任何因子或信号。
    返回 (returns, schedule)
        returns   宽表：index = 调仓日，columns = 代码
        schedule  每个调仓日一行：entry_date、exit_date
    """
    _check_unique(open_adj.index, "open_adj 的日期")
    cal = pd.DatetimeIndex(calendar).sort_values()
    rebal = pd.DatetimeIndex(rebalance_dates).sort_values()

    def _next_day(d):
        pos = cal.searchsorted(d, side="right")
        return cal[pos] if pos < len(cal) else pd.NaT

    rows, sched = {}, []
    for i, u in enumerate(rebal):
        entry = _next_day(u)
        exit_ = _next_day(rebal[i + 1]) if i + 1 < len(rebal) else pd.NaT
        sched.append({"date": u, "entry_date": entry, "exit_date": exit_})
        if pd.isna(entry) or pd.isna(exit_) or entry not in open_adj.index or exit_ not in open_adj.index:
            rows[u] = pd.Series(np.nan, index=open_adj.columns)
            continue
        p0, p1 = open_adj.loc[entry], open_adj.loc[exit_]
        rows[u] = (p1 / p0 - 1).where(np.isfinite(p1 / p0 - 1))
    out = pd.DataFrame(rows).T.reindex(columns=open_adj.columns)
    out.index.name = "date"
    return out, pd.DataFrame(sched).set_index("date")
