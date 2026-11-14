"""按成员 B 的接口手册（interfaces.md §1.1）字段构造的内存表——**不是** B 的 data/fake/。

用途：本环境拿不到 B 的 parquet，也装不了 pyarrow。测试里用这些表冒充 B 的文件，
通过 B 的 loader.py 原文（tests/fixtures/ 下的快照）读出，检查 collect_inputs 和整条
处理链能否接上 B 的读取接口。

参照 B 的 Notebook 输出放进的边界情况：
    · sh.600000 在 2016-04-25 ~ 2016-05-06 停牌：2016-04-29 仍是成分，但不在股票池
    · sh.600002 在 2016-09 ~ 2016-12 为 ST：这几个月不在股票池
    · sh.600029 自 2017-01 起调出成分
    · 行业表 "模拟行业1–5"；2016-06-30 当天行业表没有行（get_industry 返回空 Series）
    · daily 里几处 pe_ttm 缺失、一处负的 pe_ttm
"""

import numpy as np
import pandas as pd

CODES = [f"sh.6000{i:02d}" for i in range(30)]


def build(seed: int = 11):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-05", "2017-12-29")
    month_end = cal[~cal.to_period("M").duplicated(keep="last")]

    susp = (cal >= "2016-04-25") & (cal <= "2016-05-06")
    rows = []
    price = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(cal), 30)), axis=0)) * 10,
                         index=cal, columns=CODES)
    shares = np.exp(rng.normal(20.5, 0.7, 30))
    for i, d in enumerate(cal):
        for j, c in enumerate(CODES):
            suspended = c == "sh.600000" and susp[i]
            p = np.nan if suspended else price.iat[i, j]
            turn = np.nan if suspended else float(rng.uniform(0.002, 0.05))
            rows.append({
                "date": d, "code": c,
                "open_adj": p, "close_adj": p * (1 + rng.normal(0, 0.003)) if not suspended else np.nan,
                "pe_ttm": rng.normal(15, 5), "pb_mrq": abs(rng.normal(1.5, 0.5)),
                "turn": turn,
                "float_mv": np.nan if suspended else p * shares[j],
                "is_st": c == "sh.600002" and pd.Timestamp("2016-09-01") <= d <= pd.Timestamp("2016-12-31"),
                "tradestatus": 0 if suspended else 1,
            })
    daily = pd.DataFrame(rows)
    daily.loc[daily.sample(8, random_state=seed).index, "pe_ttm"] = np.nan
    daily.loc[daily.index[100], "pe_ttm"] = -30.0

    members, universe, industry = [], [], []
    for d in month_end:
        mem = [c for c in CODES if not (c == "sh.600029" and d >= pd.Timestamp("2017-01-01"))]
        members += [(d, c) for c in mem]
        day = daily[daily["date"] == d].set_index("code")
        uni = [c for c in mem if day.at[c, "tradestatus"] == 1 and not day.at[c, "is_st"]]
        universe += [(d, c) for c in uni]
        if d != pd.Timestamp("2016-06-30"):
            industry += [(d, c, f"模拟行业{CODES.index(c) % 5 + 1}") for c in mem]

    return {
        "calendar": pd.DataFrame({"date": cal}),
        "hs300_members": pd.DataFrame(members, columns=["date", "code"]),
        "universe": pd.DataFrame(universe, columns=["date", "code"]),
        "daily": daily,
        "industry": pd.DataFrame(industry, columns=["date", "code", "industry"]),
    }
