# 沪深300增强策略接口手册

本地审阅稿 · 依据《沪深300大作业 接口约定与详细分工》2026 年 11 月 9 日定稿第一部分 §1.0–§1.10。表中日期是原定交接节点。待确认事项集中在文末。

| 模块 | 负责人 | 读什么 | 产出什么 | 谁用 |
| --- | --- | --- | --- | --- |
| 数据与读取（§1.1） | B | 本地原始行情、历史成分、交易日历等 | `data/processed/` 下的 Parquet、`loader.py`、检验专用 `returns.py` | A、C、D，交易日历供全员 |
| 择时与市场状态（§1.2） | D | `index.parquet`、交易日历 | `timing.parquet`、`regime.parquet` | C 和策略组装，D 分析作图 |
| 过热过滤（§1.3） | A | `daily.parquet` 的换手与后复权收盘价、指数、历史成分 | `overheat_daily.parquet`、`overheat_flags.parquet` | C 选股，事件研究使用日表 |
| 选股（§1.4） | C | 日线、股票池、行业、指数、持有期收益、市场状态、过热标记 | 因子、IC、权重、评分和选股名单 | C、D 组装策略 |
| 策略组装（§1.5） | A 定义接口，C、D 组装 | 选股名单、择时档位、引擎收盘状态 | `Strategy.on_bar(date, ctx)` 的目标权重 | A 的回测引擎 |
| 回测（§1.6） | A | 策略、交易日历、后复权开收盘价、可交易性、配置 | 净值、成交、持仓、未成交记录、配置快照 | D 分析，B 测试 |
| 分析（§1.7） | D | 回测结果、含分红基准、择时档位 | `metrics.json`、净值图 | 全员写报告、做 PPT |
| 假数据与格式检查（§1.9） | B | 接口约定、各模块落盘结果 | `data/fake/`、`src/common/schema.py`、CI 检查 | 全员 |

## 1.0 全组通用约定

| 项目 | 接口 |
| --- | --- |
| 代码 | 全程用 BaoStock 格式，如 `sh.600000`、`sz.000001`，沪深300指数代码为 `sh.000300`。备用来源由 B 转换。 |
| 日期 | 文件日期按 `YYYY-MM-DD`，代码统一用无时区、日粒度的 `pandas.Timestamp`。 |
| 表形状 | 个股宽表以交易日为升序索引，列为股票代码。按日按股的长表含 `date`、`code`，按两列排序且不重复。各专用表的字段见下文。 |
| 单位和缺失 | 收益率、换手率、费率、权重用小数，例如 1.2% 存为 `0.012`。价格和成交额用元，成交量用股。缺失值用 `NaN`，零值按业务含义保留。 |
| 落盘格式 | 中间数据用 Parquet，回测结果用 CSV / JSON，另存 YAML 配置快照。上下游通过约定文件交接，假数据与正式数据沿用相同字段、类型和单位。 |
| 交易日与调仓 | 全组以 `calendar.parquet` 为准，通过 `get_rebalance_dates(start, end)` 取得各月最后一个交易日。 |
| 时间口径（asof） | 日期为 `t` 的产出只用 `t` 日收盘及以前已知的数据。§1.1.4 的未来收益是检验专用例外，未来收益本身禁止进入信号。收盘决策按下一交易日开盘执行。 |

改格式前先在群里同步，同时更新本手册和 `src/common/schema.py`。原定 11/10 上午全员读第一部分及 §1.10，11/10–11/11 对齐已有实现。B 在 11/10 整理接口，11/11 前交假数据。各负责人在本模块交付前补齐接口细节，遵守 §1.0。

## 1.1 数据层 · B

| `data/processed/` 文件 | 形状 | 字段和含义 | 使用方 |
| --- | --- | --- | --- |
| `calendar.parquet` | 单列 | `date`，2015-01-01 起的全部交易日 | 全员 |
| `hs300_members.parquet` | 月末长表 | `date, code`，当时的历史成分全名单 | C、D |
| `universe.parquet` | 月末长表 | `date, code`，剔除当日 ST、停牌、上市不满 126 个交易日后的股票池 | C、D |
| `daily.parquet` | 日频长表 | `date, code` 加下表字段 | A、C、D |
| `index.parquet` | 日频日期索引宽表 | `hs300_open, hs300_close` 是沪深300价格指数开收盘。`bench_tr` 是含分红基准净值，`bench_source` 为 `H00300` 或 `510300`。 | C、D |
| `tradable.parquet` | 日频长表 | `date, code, suspended, limit_up_open, limit_down_open`，后三列为布尔标记 | A |
| `industry.parquet` | 长表，可选 | `date, code, industry`。无法取得历史行业时省略整张表，C 只做市值中性化。 | C |

`universe.parquet` 只做方案 §3.3 第 1–4 步。因子缺失的处理和剔除由 C 在因子层完成。

| `daily.parquet` 字段 | 含义和口径 |
| --- | --- |
| `open_adj, high_adj, low_adj, close_adj` | 后复权开、高、低、收，元。用于收益、信号和记账。 |
| `open_raw, close_raw, preclose_raw` | 不复权开盘、收盘、昨收，元。用于判断涨跌停。 |
| `volume, amount` | 成交量（股）、成交额（元） |
| `turn` | 换手率，小数 |
| `pe_ttm, pb_mrq` | 市盈率 TTM、市净率 MRQ，保留原值和负值 |
| `float_mv` | 流通市值，元。`amount / turn`，`turn` 为 0 或缺失时返回缺失值。 |
| `is_st` | 是否 ST，布尔值 |
| `tradestatus` | `1` 正常，`0` 停牌 |
| `list_days` | 截至当天上市交易日数，整数 |

### 1.1.3 本地读取接口

日期可传 ISO 日字符串或 `pd.Timestamp`。`start`、`end` 都包含边界。下面八个函数只读本地文件。下载在 `download.py`，清洗在 `clean.py`，未来收益在 `returns.py`。

| 函数 | 读取 | 返回与边界 |
| --- | --- | --- |
| `get_calendar()` | `calendar` | 升序 `pd.DatetimeIndex`，名为 `date` |
| `get_rebalance_dates(start, end)` | `calendar` | `pd.DatetimeIndex`。先从完整日历找每月末交易日，再按范围筛选。 |
| `get_panel(field, start=None, end=None, codes=None)` | `daily` | `pd.DataFrame`，日期 × 股票代码。指定 `codes` 时按传入顺序出列，缺数据的单元格保留缺失。 |
| `get_universe(date)` | `calendar`、`hs300_members`、`universe` | 筛选后 `list[str]`。非调仓日抛 `ValueError`。本项目的样本覆盖清单若标记当期不完整，则抛 `KeyError`。 |
| `get_members(date)` | `hs300_members` | 未筛选 `list[str]`。按日期查当期快照，找不到抛 `KeyError`。 |
| `get_index(field, start=None, end=None)` | `index` | `pd.Series`，升序日期索引。按字段可读取指数开盘、收盘、含分红基准或来源。 |
| `get_tradable(date)` | `tradable` | `pd.DataFrame`，索引为 `code`，列为三项布尔标记 |
| `get_industry(date)` | `industry` | `pd.Series`，索引为 `code`。文件缺失返回 `None`，表存在但该日无行时返回空序列。 |

`use_data_dir(path)` 是现有读取模块的辅助方法。入库后默认读取项目根目录的 `data/processed/`。从审阅目录运行时，可传实际数据目录的绝对路径。Notebook 已自动指向现有假数据。

```python
from src.data.loader import get_panel, get_rebalance_dates, use_data_dir

with use_data_dir("data/fake"):
    months = get_rebalance_dates("2016-04-01", "2016-06-30")
    prices = get_panel("close_adj", start=months[0], end=months[-1], codes=["sh.600000"])
```

### 1.1.4 未来收益 · B

| `src/data/returns.py` | 返回 | Word 定稿口径 |
| --- | --- | --- |
| `get_holding_returns()` | `pd.DataFrame`，调仓日 × 股票代码 | 用 `open_adj` 计算从当期调仓日的下一交易日开盘，到下期调仓日的下一交易日开盘的收益。 |
| `get_forward_excess(horizon)` | `pd.DataFrame`，交易日 × 股票代码 | 从触发日的下一交易日开盘起计算 `horizon` 个交易日的个股收益，减同期沪深300收益。窗口为 5 或 20 个交易日。 |

§1.1.4 和 §1.10 写明由 B 统一实现，C、D 共用。未来函数随机化测试可集中排除这个检验专用模块。窗口细节、IC 可用时点与事件研究调用方见审阅说明。

## 1.2 择时与市场状态 · D

| `data/signals/` 文件 | 形状 | 字段和含义 |
| --- | --- | --- |
| `timing.parquet` | 交易日索引宽表 | `kf_level, kf_slope`（Kalman 单边滤波），`ma20, ma60, dif, dea`（均线和 MACD），`votes`（0–3），`raw_position`（1.0 / 0.6 / L），`position`（连续 2 天档位相同后才生效） |
| `regime.parquet` | 月末表，每个调仓日一行 | `date, regime, vol20, vol_pct`。`regime` 为 `up` / `range` / `risk`，`vol20` 为 20 日年化波动率，`vol_pct` 为其过去 252 日的分位。 |

`timing_position(date) -> float` 读 `position`。当日值是收盘目标，下一交易日开盘执行。图上的 ▲▼ 标记档位变化日。`regime_label(date) -> str` 仅接受调仓日，状态表覆盖全部历史月份，供 C 匹配历史 IC。

## 1.3 过热过滤 · A

| `data/signals/` 文件 | 字段 | 频率和范围 |
| --- | --- | --- |
| `overheat_daily.parquet` | `date, code, A, a, X, down, hot_and_down` | 每个交易日 × 当时成分股。`A` 是异常换手倍数，`a` 是分位，`X` 是 5 日相对涨幅。日表用于事件研究。 |
| `overheat_flags.parquet` | `date, code` | 只存调仓日及之前 4 个交易日出现过 `hot_and_down` 的股票，`date` 记录调仓日。 |

`overheat_flags(date) -> set[str]` 返回当期剔除名单，该日无记录时返回空集合。

## 1.4 选股 · C

| `data/signals/` 文件 | 字段 | 口径 |
| --- | --- | --- |
| `factors_raw.parquet` | `date, code, EP, BP, MOM, REV, LowBeta` | 调仓日 × 股票池的原始因子 |
| `factors_z.parquet` | 同上 | 去极值、补缺、标准化、中性化、再标准化、乘方向后，分数越高越好 |
| `ic.parquet` | `date, factor, rank_ic, mature_date` | `date` 为持有期开始的调仓日。Word 定稿写 `mature_date` 为下一个调仓日，当日及之后可用。与实际退出开盘时点的冲突见审阅说明。 |
| `factor_weights.parquet` | `date, method, factor, weight, fallback` | `method` 为 `equal` / `ic` / `cond_ic`，`fallback` 记录是否触发退回等权等规则 |
| `scores.parquet` | `date, method, code, score, rank` | 名次从 1 开始 |
| `selection.parquet` | `date, method, filter_on, code` | 每期最终选中的 50 只，已应用过热剔除和缓冲区 |

日期为 `u` 的历史 IC 对应 `regime_label(u)`，即持有期开始时的状态。定稿要求月末 `t` 只用 `mature_date <= t` 的记录。

`factor_scores(date, method) -> pd.Series` 返回以股票代码为索引的总分。`select_stocks(date, method, filter_on, prev_selected) -> list[str]` 按方案 §5.6 返回选股名单，缓冲区使用上一期选股名单。

## 1.5 策略接口 · A 定义，C、D 组装

策略由 `Strategy(config: dict)` 初始化。引擎每个交易日收盘后调用一次 `on_bar(date, ctx) -> dict[str, float] | None`。返回字典时，键是股票代码，目标权重之和不超过 1，余额为现金，订单在下一交易日开盘执行。返回 `None` 时不生成新订单。

| 只读 `ctx` 字段 | 含义 |
| --- | --- |
| `weights` | 收盘后的实际持仓权重 `dict[str, float]` |
| `nav, cash` | 当日收盘净值、现金 |
| `is_rebalance` | 当日是否调仓，布尔值 |

| 收盘情况 | `src/strategy/composite.py` 的处理 |
| --- | --- |
| 调仓日，含同日档位变化 | 取当期 50 只股票，每只权重为 `position(date) / 50`。 |
| 非调仓日，档位变化 | 用 `新 g / 旧 g` 缩放 `ctx.weights`，保留持有股票。 |
| 其余交易日 | 返回 `None`，避免因权重漂移每日再平衡。 |

例如，目标仓位 60% 时，月末每只股票权重为 `0.6 / 50 = 0.012`。V0–V6 和双均线保底版共享策略接口，通过配置开关区分。

## 1.6 回测结果 · A

`run_backtest(strategy: Strategy, config: dict) -> dict[str, pd.DataFrame]` 同时写入 `results/<config.run_name>/`。引擎读取 `calendar`、`daily` 的 `open_adj / close_adj` 与 `tradable`。基准在分析层读取。

| 文件 | 字段 |
| --- | --- |
| `nav.csv` | `date, nav, cash, mv, exposure, turnover, cost`。实际仓位为 `mv / nav`，换手为当日成交额 / 前一日净值，成本为当日佣金、印花税和滑点之和。 |
| `trades.csv` | `date, code, side, price, shares, amount, commission, stamp_tax, slippage, reason`。`side` 为 `buy` / `sell`，`reason` 为 `rebalance` / `timing` / `retry`。 |
| `positions.csv` | `date, code, shares, close_adj, mv, weight` |
| `unfilled.csv` | `date, code, side, reason`。原因枚举为 `suspended` / `limit_up` / `limit_down` / `t_plus_1`。 |
| `config.yaml` | 本次运行的配置快照 |

## 1.7 指标与图 · D

| 函数 | 用途 |
| --- | --- |
| `compute_metrics(nav: pd.Series, bench: pd.Series, rf=0.02, periods=None) -> dict` | 计算分区间指标 |
| `plot_nav(run_dir, bench, timing_df) -> None` | 画方案 §9.5 第 1 张净值图 |

`results/<run_name>/metrics.json` 顶层包含 `run_name`、`benchmark`、`in_sample`、`out_sample`、`full`。三个区间均包含 `cum_ret, ann_ret, max_dd, sharpe, ann_vol, excess_ann, ir, te, calmar, monthly_win, turnover_ann, total_cost`。报告和 PPT 引用的业绩数字以该文件为准。

## 1.8 主配置 · 全员

`configs/main.yaml` 的字段与 Word 定稿一致。联调假数据时将 `data_dir` 改为 `data/fake/`。V0–V6 在 `configs/ablation/` 各有一份覆盖配置，只写有变化的键，例如 V4 改 `timing.enabled` 为 `true`、`overheat.enabled` 与 `selection.buffer_on` 为 `false`。

```yaml
run_name: V6_main
data_dir: data/processed/
dates: {warmup_start: 2015-01-01, is_start: 2016-01-01, is_end: 2021-12-31,
        oos_start: 2022-01-01, oos_end: 2026-10-30}
capital: 10000000
cost: {commission: 0.00025, stamp_before: 0.001, stamp_after: 0.0005,
       stamp_change_date: 2023-08-28, slippage: 0.001}
timing: {enabled: true, lambda_l: 0.1, lambda_b: 0.001, ma: [20, 60],
         macd: [12, 26, 9], low_position: 0.3, confirm_days: 2}
regime: {vol_window: 20, vol_lookback: 252, vol_pct: 0.8}
factors: {list: [EP, BP, MOM, REV, LowBeta], neutralize: true,
          beta_window: 120, method: cond_ic, icir_lookback: 12, tau: 12}
selection: {n_hold: 50, buffer_rank: 70, buffer_on: true}
overheat: {enabled: true, pct: 0.9, rel_ret: 0.05, lookback: 5}
benchmark: {main: bench_tr, rf: 0.02}
```

## 1.9 假数据、联调与格式检查

B 的生成入口为 `python -m src.data.make_fake --out data/fake/`。约定覆盖 2015–2017 年、30 只 `sh.6000xx` 假股票和随机游走价格，包含停牌、开盘涨停、ST、成分调出和缺失值。审阅 Notebook 直接读现有假数据。

| 下游 | 依赖和原定交接 | 交接前怎么做 |
| --- | --- | --- |
| C 因子层 | B 的日线、股票池、行业（11/11） | 用假数据 |
| C 条件 IC | D 的市场状态（11/12） | 20 日线 > 60 日线则 `up`，其余为 `range`，同格式落盘 |
| D 择时 | B 的指数表（Word §1.9.2 标注 11/6） | 用假数据中的指数 |
| A 过热过滤 | B 的换手率和复权收盘价（11/11） | 用假数据 |
| D 分析层 | A 的净值和成交（11/14） | 用手写的三列假 `nav.csv` |
| A 引擎 | B 的日线和可交易性（Word §1.9.2 标注 11/11） | 用带停牌、涨停样例的假数据 |
| A 引擎 | C、D 的真实策略（11/18） | 双均线策略和随机选 50 只的 `RandomStrategy` |
| C、D 组装 | A 的引擎（11/14） | 读选股与择时文件，离线检查权重 |

B 原定于 11/21 前完成 `src/common/schema.py` 和 CI。每种文件设一个 `check_xxx(df)`，检查列名、类型、单位（如 `turn < 1`）、日股表唯一键和日期是否属于交易日历。各模块落盘前检查，CI 用假数据跑全流程。

## 1.10 已定事项

| 事项 | 定稿决定 | 理由 |
| --- | --- | --- |
| 股票代码 | 统一用 BaoStock 格式，B 转换备用来源 | 主源可原样使用，减少转换 |
| 缓冲区里的“已持有” | 上一期 `selection.parquet` 的选股名单 | 选股可脱离成交结果离线计算，便于复现 |
| 历史 IC 对应的市场状态 | 持有期开始的调仓日状态 | 与当时可知的信息和当前决策时点一致 |
| 未成交旧订单遇到新调仓 | 旧订单作废，以最新目标权重为准 | 避免新旧订单叠加造成超买或超卖 |
| 未来收益由谁维护 | B 统一写在 `src/data/returns.py`，Word 约定 C、D 共用 | 统一检验口径，集中隔离使用未来数据的代码 |

## 审阅说明 · 待全组确认

| 待确认 | 定稿及需决定的细节 |
| --- | --- |
| IC 成熟日（§1.1.4、§1.4） | 定稿写为下一个调仓日，但持有期退出使用该调仓日的下一交易日开盘。建议以实际退出开盘日作为成熟日，确保月末收盘只用当时已经实现的收益所算出的 IC。 |
| 事件收益窗口（§1.1.4） | 定稿明确从次日开盘起算 5 / 20 个交易日。建议确认终点为窗口内第 N 个交易日收盘，超额扣同窗口的沪深300价格指数收益。 |
| 日频历史成分生效日（§1.1、§1.3） | 月末快照和事件研究的日频成分是两种输入。建议核实调整生效交易日及日频覆盖，严格事件研究排除未核实区间。 |
| 未来收益的调用方（§1.1.4、§1.10） | 接口章节写 C、D 共用，分工表另把事件研究和 `returns.py` 交给 A 使用。请全组统一调用方的文档表述。 |
| 假数据与持仓规模（§1.4、§1.9） | 30 股假数据可验收读取接口及交易边界。需要验收固定 50 股的完整策略时，需全组另定足量测试样本或测试配置。 |
| 多维表唯一键（§1.0、§1.4、§1.9） | 全组通用约定用 `(date, code)`，同日同股在评分或选股表可按不同方法或过滤开关出现。需确认各表的唯一键和排序规则，再写入 `schema.py`。 |

当前代码交付范围是 §1.1.3 的读取模块及 Notebook。上述事项留待全组定口径。
