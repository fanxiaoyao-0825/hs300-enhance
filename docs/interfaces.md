# 全组模块接口手册（R1–R13 更新版）

> 本稿根据 2026-11-14 接口统一稿更新。R1–R13 已确认；O1–O4 未决。已确认的接口规则不代表各模块已经全部实现，代码仍需组内审查。

来源为《沪深300大作业_接口约定与详细分工_2026-11-09定稿》第一部分。

对应方案 v1.1 第 8.6 节的细化版。8.6 节只写了函数名，比如 regime_label(date) -> str，没有写清楚：数据长什么样（股票代码写法、换手率是 1.2 还是 0.012）、谁需要多长的历史（C 要每个历史月份的状态标签）、某条数据从什么时候起才能用（IC 要到实际退出开盘日才成熟）、引擎什么时候下单。

做法：每一层把结果存成固定格式的文件，下一层只读文件。上游还没做完时，先读格式完全相同的假数据；真数据到了直接替换，下游代码不用改。这样四个人可以同时开工，不用排队等。

| 时间 | 要做的事 | 谁 |
| --- | --- | --- |
| 11/10（周二）上午 | 每人读完第一部分和第 1.10 节的决定 | 全员 |
| 11/10 – 11/11 | 按约定调整已写好的代码。不用推翻，大多只是改列名和单位 | 全员 |
| 11/10（周二） | 把第一部分放进仓库 docs/interfaces.md | B |
| 11/10–11/11 | 假数据生成器（1.9.1 节） | B |
| 各自交付日之前 | 第一部分里自己负责的那一节，边写边补细节，但不能违反 1.0 节的通用约定 | 各负责人 |

改动规则
接口定下来以后，谁要改格式，先在群里说一声，并同时改 docs/interfaces.md 和格式检查代码 schema.py。

## 1.0 全组通用约定（最先统一）

| 项目 | 约定 |
| --- | --- |
| 股票代码 | 全程用 baostock 格式：sh.600000、sz.000001；指数 sh.000300。不允许出现其他写法 |
| 日期 | 代码里用 pandas.Timestamp（无时区、只到日）；文件里存 YYYY-MM-DD |
| 宽表 | index = 交易日（升序），columns = 股票代码 |
| 长表 | 字段、排序与唯一键按各表粒度定义，详见 R12；并非全部使用 (date, code) |
| 单位 | 收益率、换手率、费率、权重一律小数（1.2% 存为 0.012）；价格单位元；成交额单位元 |
| 缺失 | 一律 NaN，不能用 0 表示缺失 |
| 文件格式 | 中间数据用 parquet；回测结果用 csv / json（方便看、方便放 PPT） |
| 交易日历 | 只认 calendar.parquet（B 产出），任何人不得自己按自然日推算 |
| 调仓日 | 只认 get_rebalance_dates(start, end)：每月最后一个交易日 |
| asof 原则 | 所有带 date 的产出，这一行只能用到 date 当天收盘及以前的数据。唯一例外是 1.1.4 的“未来收益”，只用于检验，禁止进入任何信号 |

## 1.1 数据层（成员 B）→ 产出 data/processed/

### 1.1.1 文件清单

| 文件 | 形状 | 列 | 谁读 |
| --- | --- | --- | --- |
| calendar.parquet | 一列 | date：2015-01-01 起全部交易日 | 全员 |
| hs300_members.parquet | 长表 | date（调仓日）、code：当天的历史成分股，未剔除 | C、D |
| membership_daily.parquet | 长表 | date（交易日）、code：已核实的当日成分股；未核实区间不用于事件研究（R4） | A |
| universe.parquet | 长表 | date（调仓日）、code：已剔除 ST、停牌、上市不满 126 个交易日（方案 3.3 第 1–4 步） | C、D |
| daily.parquet | 长表 | 见 1.1.2 | A、C、D |
| index.parquet | 宽表 | hs300_open、hs300_close（价格指数）、bench_tr（含分红基准净值）、bench_source（"H00300" 或 "510300"） | C、D |
| tradable.parquet | 长表 | date、code、suspended、limit_up_open、limit_down_open（均为 bool） | A |
| industry.parquet | 长表 | date、code、industry。取不到历史行业就不生成这个文件，下游自动退回只做市值中性化 | C |

方案 3.3 第 5 步“剔除因子缺失的股票”由 C 在因子层做，不在 universe.parquet 里做。

### 1.1.2 daily.parquet 字段

| 列 | 含义 | 口径 |
| --- | --- | --- |
| open_adj、high_adj、low_adj、close_adj | 后复权价 | 算收益、信号、记账 |
| open_raw、close_raw、preclose_raw | 不复权价 | 只用于判断涨跌停 |
| volume、amount | 成交量（股）、成交额（元） |  |
| turn | 换手率 | 小数 |
| pe_ttm、pb_mrq | 市盈率 TTM、市净率 MRQ | 原值，负值保留 |
| float_mv | 流通市值（元） | amount ÷ turn；turn 为 0 或 NaN 时为 NaN |
| is_st | 是否 ST | bool |
| tradestatus | 交易状态 | 1 = 正常，0 = 停牌 |
| list_days | 截至当天的上市交易日数 | int |

### 1.1.3 读取函数（src/data/loader.py）

```python
get_calendar() -> pd.DatetimeIndex
get_rebalance_dates(start, end) -> pd.DatetimeIndex     # 每月最后一个交易日
get_panel(field, start=None, end=None, codes=None) -> pd.DataFrame  # 宽表
get_universe(date) -> list[str]                         # 只接受调仓日
get_members(date) -> list[str]
get_index(field, start=None, end=None) -> pd.Series
get_tradable(date) -> pd.DataFrame                      # index=code
get_industry(date) -> pd.Series | None                  # 文件不存在时返回 None
```

这些函数只读文件。下载、清洗另写在 download.py、clean.py 里，别人不需要调用。

### 1.1.4 未来收益（检验专用，src/data/returns.py，B 写，C、D 共用）

```python
get_holding_returns() -> pd.DataFrame
# 宽表，index = 调仓日 t，columns = code
# 值 = 从 t 的下一交易日开盘，到下一个调仓日的下一交易日开盘的收益（open_adj，方案 5.3）

get_forward_excess(horizon) -> pd.DataFrame
# 宽表，index = 每个交易日 t
# R2：个股 open_adj[t+N+1] / open_adj[t+1] - 1，减去同期 hs300_open 价格指数收益；N=5 或 20。
# 如需 R2 缺失原因：returns, reasons = get_forward_excess(5, return_reasons=True)；下游必须保存或报告 reasons。
```

为什么放在数据层统一写
B 统一维护；C 的 IC 检验使用持有期函数，事件研究按 O1 的临时分工调用未来超额收益函数。未来收益不得进入信号，CI 调用白名单见 R3。

## 1.2 择时层（成员 D）→ 产出 data/signals/

timing.parquet（宽表，index = 每个交易日）

| 列 | 含义 |
| --- | --- |
| kf_level、kf_slope | Kalman 单边滤波结果 x̂(t\|t) |
| ma20、ma60、dif、dea | 均线与 MACD |
| votes | 看多票数 0–3 |
| raw_position | 当天投票对应的档位（1.0 / 0.6 / L） |
| position | 经过“连续 2 天相同才生效”后的档位 g |

语义：position 在第 t 行 = t 日收盘时决定的目标仓位，t+1 日开盘执行。position 相对前一天发生变化的日期，就是净值图上的 ▲▼ 加减仓点。

regime.parquet（长表，只在调仓日有行）

| 列 | 含义 |
| --- | --- |
| date | 调仓日 |
| regime | "up" / "range" / "risk" |
| vol20 | 20 日年化波动率 |
| vol_pct | vol20 在过去 252 日中的分位 |

必须提供全部历史月份的标签，而不是只给当月。C 做条件 IC 时，要知道每个历史 IC 月份当时属于哪个状态。

```python
timing_position(date) -> float     # = timing.parquet.loc[date, "position"]
regime_label(date) -> str          # 只接受调仓日
```

## 1.3 过热过滤（成员 A）→ 产出 data/signals/

| 文件 | 列 | 说明 |
| --- | --- | --- |
| overheat_daily.parquet | date、code、A、a、X、down、hot_and_down | 每个交易日 × 当时成分股；事件研究用 |
| overheat_flags.parquet | date（调仓日）、code | 只放触发的股票：调仓日及之前 4 个交易日内出现过 hot_and_down |

```python
overheat_flags(date) -> set[str]   # 文件里没有该日期时返回空集合
```

## 1.4 选股层（成员 C）→ 产出 data/signals/

| 文件 | 列 | 说明 |
| --- | --- | --- |
| factors_raw.parquet | date、code、EP、BP、MOM、REV、LowBeta | 调仓日 × 股票池；未处理 |
| factors_z.parquet | 同上 | 去极值、补缺、标准化、中性化、再标准化、乘方向之后（越高越好） |
| ic.parquet | date、factor、rank_ic、mature_date | date = 调仓日 t；mature_date = 下一调仓日后的下一个交易日（实际退出开盘日）。决策日 u 只能使用 `mature_date ≤ u` 的 IC；末期缺日期为 NaT（R1） |
| factor_weights.parquet | date、method、factor、weight、fallback | method ∈ equal / ic / cond_ic；fallback 记录是否触发了“退回等权”等边界规则 |
| scores.parquet | date、method、code、score、rank | rank 从 1 开始 |
| selection.parquet | date、method、filter_on、code | 每个调仓日最终选中的 50 只（已做过热剔除和缓冲区） |

IC 与状态的对应：日期为 u 的 IC 记录，对应的状态取 regime_label(u)，也就是该持有期开始时的状态。t 月末只用 mature_date ≤ t 的记录，不会提前用到信息。

```python
factor_scores(date, method) -> pd.Series      # index=code，值=score
select_stocks(date, method, filter_on, prev_selected) -> list[str]   # 方案 5.6 的 1–5 步
```

## 1.5 策略接口（成员 A 定义，C、D 组装）

```python
class Strategy:
    def __init__(self, config: dict): ...

    def on_bar(self, date, ctx) -> dict[str, float] | None:
        """每个交易日收盘后由引擎调用一次。
        返回 None = 不调整，引擎当天不下单；
        返回 dict = 新的目标权重 {code: weight}，权重之和 <= 1，其余为现金。
        引擎只在返回 dict 的第二天开盘下单。"""
```

| ctx 字段（引擎传入，只读） | 含义 |
| --- | --- |
| ctx.weights | dict[code, float]，当天收盘后的实际持仓权重 |
| ctx.nav、ctx.cash | 当天收盘净值、现金 |
| ctx.is_rebalance | bool，当天是否是调仓日 |

完整策略 on_bar 的规则（src/strategy/composite.py）：

调仓日：取 selection.parquet 当期 50 只，每只权重 = position(date) ÷ 50。

非调仓日，且 position 相对昨天变了：把 ctx.weights 整体乘以“新 g ÷ 旧 g”（只改比例，不换股，对应方案 4.2）。

其余日子：返回 None。

调仓日和档位变化在同一天：按第 1 条处理。

关键一条
必须在不调仓的日子返回 None。如果每天都返回目标权重，引擎会因为价格漂移每天做小额再平衡，换手和成本都会算错。

V0–V6 和双均线保底版都实现同一个 Strategy 接口，只靠配置开关区分（见 1.8）。

## 1.6 回测层（成员 A）→ 产出 results/<run_name>/

```python
run_backtest(strategy: Strategy, config: dict) -> dict[str, pd.DataFrame]
# 同时把下面的文件写到 results/<config.run_name>/
```

| 文件 | 列 |
| --- | --- |
| nav.csv | date、nav、cash、mv、exposure（实际仓位 = mv ÷ nav）、turnover（当天成交额 ÷ 前一天净值）、cost（当天佣金 + 印花税 + 滑点） |
| trades.csv | date、trade_id、code、side（buy / sell）、price、shares、amount、commission、stamp_tax、slippage、reason（rebalance / timing / retry） |
| positions.csv | date、code、shares、close_adj、mv、weight |
| unfilled.csv | date、order_id、code、side、reason（suspended / limit_up / limit_down / t_plus_1） |
| config.yaml | 本次运行的配置快照 |

引擎读取 daily.parquet 的 open_adj / close_adj、tradable.parquet、calendar.parquet。引擎不读基准，基准对比全部在分析层做。

## 1.7 分析层（成员 D）→ 产出 results/<run_name>/

```python
compute_metrics(nav: pd.Series, bench: pd.Series, rf=0.02, periods=None) -> dict
plot_nav(run_dir, bench, timing_df) -> None     # 方案 9.5 第 1 张图
```

metrics.json 结构如下。报告和 PPT 上的所有数字一律取自这个文件。

```jsonc
{
  "run_name": "V6_main",
  "benchmark": "H00300",
  "in_sample":  {"cum_ret": 0, "ann_ret": 0, "max_dd": 0, "sharpe": 0,
                 "ann_vol": 0, "excess_ann": 0, "ir": 0, "te": 0,
                 "calmar": 0, "monthly_win": 0, "turnover_ann": 0, "total_cost": 0},
  "out_sample": { ...同上... },
  "full":       { ...同上... }
}
```

## 1.8 配置文件 configs/main.yaml（全员读，键名先定死）

```yaml
run_name: V6_main
data_dir: data/processed/        # 用假数据时改成 data/fake/
dates:   {warmup_start: 2015-01-01, is_start: 2016-01-01, is_end: 2021-12-31,
          oos_start: 2022-01-01, oos_end: 2026-10-30}
capital: 10000000
cost:    {commission: 0.00025, stamp_before: 0.001, stamp_after: 0.0005,
          stamp_change_date: 2023-08-28, slippage: 0.001}
timing:  {enabled: true, lambda_l: 0.1, lambda_b: 0.001, ma: [20, 60],
          macd: [12, 26, 9], low_position: 0.3, confirm_days: 2}
regime:  {vol_window: 20, vol_lookback: 252, vol_pct: 0.8}
factors: {list: [EP, BP, MOM, REV, LowBeta], neutralize: true,
          beta_window: 120, method: cond_ic, icir_lookback: 12, tau: 12}
selection: {n_hold: 50, buffer_rank: 70, buffer_on: true}
overheat:  {enabled: true, pct: 0.9, rel_ret: 0.05, lookback: 5}
benchmark: {main: bench_tr, rf: 0.02}
```

V0–V6 在 configs/ablation/ 下各一个文件，只覆盖需要改的键。例如 V4 = timing.enabled: true、overheat.enabled: false、selection.buffer_on: false。

## 1.9 假数据与并行开工

### 1.9.1 假数据生成器（成员 B，11/11 前）

python -m src.data.make_fake --out data/fake/

基础层为 30 只假股票（代码用 sh.6000xx 格式），2015-01-01 至 2017-12-31，随机游走价格；完整 50 股集成测试须按 R13 扩容并检查候选数。

生成 1.1 节的全部文件，列名、类型、单位与真数据完全相同。

刻意放进几种边界情况：1 只中途停牌、1 只开盘涨停、1 只 ST、1 只中途调出成分股、几处 NaN。

### 1.9.2 谁在等谁，先用什么顶上

| 我是 | 我要读 | 上游最晚 | 在那之前先用 |
| --- | --- | --- | --- |
| C 因子层 | daily / universe / industry | B，11/11 | 假数据 |
| C 条件 IC | regime.parquet | D，11/12 | 临时规则：20 日线 > 60 日线 → up，否则 range；同格式落盘 |
| D 择时 | index.parquet | B，11/6 | 应已到位；否则用假数据中的指数 |
| A 过热过滤 | daily 的 turn、close_adj | B，11/11 | 假数据 |
| D 分析层 | nav.csv / trades.csv | A，11/14 | 手写一个 3 列的假 nav.csv |
| A 引擎 | daily / tradable | B，11/11 | 假数据（含停牌、涨停等边界情况） |
| A 引擎 | 真实 Strategy | C+D，11/18 | 双均线策略 + 随机选 50 只的 RandomStrategy |
| C+D 组装 | 引擎 | A，11/14 | 组装只依赖 selection、timing 文件，可先离线检查权重 |

### 1.9.3 格式检查（成员 B，src/common/schema.py，11/21 前随 CI 完成）

各表落盘前调用 schema.validate_table(name, df)，检查必需字段、R12 复合唯一键及排序。原定稿还要求类型、单位和交易日历检查；本版 schema 尚未覆盖，需后续补齐，不能将结构检查通过视为完整质量验收。CI 用假数据跑全流程仍待实现。

## 1.10 已定事项与理由

下面 5 个问题原方案没有写清楚，不定下来，各人就会按自己的理解写。现在全部定下，直接按此执行。

| # | 问题 | 决定 | 理由 |
| --- | --- | --- | --- |
| 1 | 股票代码用什么格式？ | 全程用 baostock 格式：sh.600000 | 主数据源就是 baostock，原样保留不用转换，少一个出错环节。akshare 备用数据进来时，由 B 在数据层统一转成这个格式，其他人不用管 |
| 2 | 缓冲区里“已持有”的股票，指上一期选股名单，还是引擎里实际成交后的持仓？ | 上一期选股名单（selection.parquet 的上一期） | ① 选股可以离线一次算完，不依赖引擎，C 不用等 A；② 结果完全可复现，便于对照实验；③ 两者只在“涨停没买进”时有差别，这种情况很少，而且引擎会在后续交易日继续尝试买入，影响很小，在报告里说明即可 |
| 3 | 每条历史 IC 对应哪个市场状态？ | 持有期开始时（调仓日 u）的状态标签 | ① 做决策时只知道开始时的状态；用持有期结束时的标签，等于用了未来信息；② 和当前决策时点一致：t 月末也是用调仓日的状态去匹配历史 |
| 4 | 未成交订单顺延时，当天又遇到新的调仓日怎么办？ | 旧订单作废，以新的目标权重为准 | ① 新目标已经包含最新信息，旧订单没有继续执行的理由；② 新旧订单叠加可能造成超买或超卖；③ 实现最简单，引擎只需维护一份目标 |
| 5 | 持有期收益、事件研究的未来收益，谁来写？ | B 统一写在 src/data/returns.py；按 R3 白名单调用，事件研究分工依 O1 | ① 这是全项目唯一允许看未来的代码，集中在一处，口径一致；② 做未来函数随机化测试时只需排除这一个文件；③ B 本来就负责数据和测试，最清楚口径 |


## 1.11 确认变更与现状说明

| 项目 | 原文／先前实现 | 确认后 |
| --- | --- | --- |
| IC 成熟 | 原文下一调仓日 | R1 下一调仓日后的实际退出开盘日 |
| 事件窗口 | 原文未写终点；此前示例为第 N 日收盘 | R2 第 1 日开盘到第 N+1 日开盘，股票及价格指数同窗 |
| 日频成分 | 仅月末名单 | R4 另加日频文件；未核实区间不可进入事件研究，读取函数仍待 O4 |
| 唯一键 | 普遍按 date、code | R12 各表复合键，交易及未成交另有 trade_id、order_id |
| 数据缺口 | 按字符串识别 | R6 DataGapError；R5 跳过并醒目披露，不吞其他错误 |
| 样本规模 | 30 股与正式 50 股未衔接 | R13 30 股基础测试、扩容后的完整集成测试 |

**实现状态**：本分支的 `returns.py` 已按 R2 调整并完成假数据离线检查；正式数据与事件研究接入仍需验证。

**R6 调用示例**（loader 新版部署且 C 端完成更新后）：
```python
from src.data.loader import DataGapError, get_universe
try:
    codes = get_universe(date)
except DataGapError as exc:
    # 收集日期、exc.kind、exc 并按 R5 汇总；仅跳过这个调仓日
    print(date, exc.kind, str(exc))
```
B 新版部署前，C 沿用两个原始报错前缀；部署后双方确认使用同一版 loader，再切换按 DataGapError 类型识别。其他错误继续抛出。

**schema 结构检查**：`from src.common.schema import validate_table; validate_table("selection", frame)`；通过返回 `None`，未知表抛 `KeyError`，缺字段、空键、重复完整键、无序抛 `ValueError`。日期列或名称为 date 的日期索引支持日期作为键；不覆盖数值单位、数据覆盖完整性、交易日历及正式验收。

**待决 O1–O4**：O1 事件研究当前负责人调用并注明、A/D 后定分工；O2 假数据是否入仓由 B 决定，暂按当前仓库状态；O3 策略净值暂保持现状并在报告中注明；O4 日频成分读取函数名和核验记录格式由 B 后定，A 暂不自写读取逻辑。讨论稿的 R14、路径、事件输出及其他新增建议均尚待确认，不作为本稿正式规则。


---

# 附录：全组确认的 R1–R13 详细规则

## 一、决定总览

| 编号 | 主题 | 统一口径（一句话） | 负责人 | 影响谁 |
| --- | --- | --- | --- | --- |
| R1 | IC 成熟日 | `mature_date` = 持有期实际退出开盘的交易日 | C | B（文档）、C |
| R2 | 事件未来收益窗口 | 触发次日开盘 → 第 N+1 个交易日开盘；个股用 `open_adj`，基准用 `hs300_open`；基准为价格指数 | B 实现 | A/D（见 O1） |
| R3 | `returns.py` 的维护与调用 | B 唯一维护；按函数白名单调用；其他人不得另写正式收益算法 | B | A、C、D |
| R4 | 日频历史成分 | 新增 `membership_daily.parquet`；按相邻月末名单比较、查公告定生效日；未核实区间不进入事件研究 | B | A |
| R5 | 缺失月份 | **一律跳过，醒目报告**；不提供“发现缺口就停止”的正式流程 | C（取数）、D（报告） | 全组 |
| R6 | 数据缺口的识别 | B 定义 `DataGapError(KeyError)`；改好前两句报错文字不得修改 | B、C | B、C |
| R7 | 文件位置 | 读取模块 `src/data/loader.py`，假数据 `data/fake/`；Notebook 不自动搜索 | B | 全组 |
| R8 | 行业补缺 | 行业中位数 → 当期全体中位数 → 仍缺则剔除；逐股记录补缺方式 | C | C |
| R9 | 统计与分组边界 | ddof 一律为 1；MAD=0 不截尾；标准差=0 时 z 值取 0；并列同组；不足 5 组则整期不可用 | C、D | C、D |
| R10 | 五分组收益缺失 | 只用有效收益等权；缺失不当 0；披露原始数、有效数、覆盖率 | C | C、D |
| R11 | 累计净值缺期 | 分段累计：缺失期为 NaN，缺口后另起一段、从 1 开始，图上断开并标出断点 | C（计算）、D（作图） | C、D |
| R12 | 表的唯一键 | 逐表定义复合唯一键，由 `schema.py` 统一检查 | 各表生产者、B 汇总 | 全组 |
| R13 | 测试分层 | 30 只做基础测试；另建足量样本做 50 只完整集成测试；候选不足 50 只必须报错 | B、A、C | A、B、C |

---

## 二、时间与收益口径

### R1 IC 成熟日

**规则**
- 设调仓日依次为 t₁, t₂, …。第 k 期的持有期收益：
  - 买入：t_k 之后的下一个交易日开盘，价格用 `open_adj`；
  - 卖出：t_{k+1} 之后的下一个交易日开盘，价格用 `open_adj`；
  - 收益 = 卖出价 ÷ 买入价 − 1。
- **`mature_date` 必须等于卖出那天**，即 t_{k+1} 之后的下一个交易日；**不是** t_{k+1}。
- 在决策日 u（调仓日收盘后做决策）只能使用 `mature_date ≤ u` 的 IC。普通 IC 加权、条件 IC、ICIR、因子权重都适用这一条。
- 卖出日超出交易日历时（样本末尾），`mature_date` 记为 NaT，该条 IC 不得使用。

**例子**：第一期调仓日 2026-01-30，下一个调仓日 2026-02-27，2026-02-27 之后的下一个交易日是 2026-03-02，所以这条 IC 的 `mature_date` = 2026-03-02。在 2026-02-27 做决策时不能用它，从 2026-03-02 起才能用。

**字段**：`ic.parquet` 的列为 `date, factor, rank_ic, mature_date`。`date` 是调仓日 t_k，`mature_date` 按本条规则填写。

**验收测试（必须有）**：把决策日 u 之后的所有价格随机打乱，u 当天可用的 IC 必须完全不变。C 的 Notebook 第 8.3 节是这个检验的示例：按本规则差异为 0；按交接稿原写法差异为 0.4578。

**现状**：C 的 `mature_dates(rule="exit_open")` 已按本规则实现，不需要改代码。

**取代**：交接稿 §1.4 p.6 中“`mature_date` 是下一个调仓日”的写法。

### R2 事件未来 5 / 20 日收益窗口

**规则**（`get_forward_excess(horizon)`，`horizon` 只取 5 或 20）
- 事件日（触发日）记为第 0 日，**不计入窗口**。
- 第 1 日是事件日之后的下一个交易日；按 `calendar.parquet` 数交易日，**不得**按自然日加天数。
- 个股收益 = `open_adj`[第 N+1 日] ÷ `open_adj`[第 1 日] − 1，即开盘到开盘，正好持有 N 个完整交易日。
- 基准收益 = `hs300_open`[第 N+1 日] ÷ `hs300_open`[第 1 日] − 1，**必须与个股完全同一窗口**。
- 超额收益 = 个股收益 − 基准收益。
- 基准用沪深300**价格指数**（不含分红）。报告中必须注明“基准为价格指数，不含分红；个股为复权价”，事件研究的超额收益会因此略为偏高。
- 第 1 日或第 N+1 日缺价、停牌、超出日历：结果记 NaN 并记录原因，**不得**填 0。

**例子**（假设下列日期都是交易日）：事件日 2026-11-10；第 1 日 11-11 开盘买入；N=5 时，第 6 日 11-18 开盘卖出。个股 10.00 → 10.80 涨 8%，指数 4000 → 4080 涨 2%，超额收益为 6 个百分点。

**理由**：与 R1 的持有期收益用同一种写法（`open_adj` 开盘到开盘），`returns.py` 的两个函数规则统一。

**验收测试（必须有）**：事件日不计入；按交易日历数天；个股和指数窗口相同；手算 5 日、20 日各一例；缺价得 NaN。

**取代 / 补充**：交接稿 §1.1.4 p.4 和完整方案 §6.4 p.12 只规定了起点，本条补全了终点、价格字段和基准。

### R3 `src/data/returns.py` 的维护与调用

**规则**
- **B 是唯一维护者**。正式的持有期收益和事件未来收益**只能**由 `returns.py` 计算，其他模块**不得**另写一套正式算法。
- 调用关系：

| 函数 | 用途 | 允许调用的代码 |
| --- | --- | --- |
| `get_holding_returns()` | 调仓日因子值配下一期持有收益：IC、五分组 | C 的 IC / 五分组检验代码，以及测试 |
| `get_forward_excess(horizon)` | 事件后 5 / 20 日超额收益 | 事件研究代码（由谁调用见 O1），以及测试 |

- **未来收益不得进入信号计算**。因子原值计算、择时、过热过滤、选股打分的代码里不得调用这两个函数。历史 IC 只能按 R1 的成熟规则，通过权重间接进入信号。
- **CI 白名单检查（B 实现）**：两个函数名只允许出现在白名单文件中，即上表“允许调用的代码”对应的文件和 `tests/`。白名单的具体路径由 B 写在 CI 配置里。出现在白名单以外的文件，CI 必须报错。
- C 的 `demo_holding_returns()`：B 的 `returns.py` 交付后，C 的正式 IC 检验必须改用 `get_holding_returns()`；`demo_holding_returns()` 只能留在构造数据的单元测试中，不得用于正式结果。

---

## 三、数据范围与读取

### R4 日频历史成分

**规则**
- 保留月末快照 `hs300_members.parquet`（字段 `date, code`），用于月度股票池。
- 新增 `membership_daily.parquet`：字段 `date, code`，每个交易日一份当日的沪深300成分名单，供事件研究和 A 的 `overheat_daily.parquet`（“每个交易日 × 当时成分股”）使用。
- 生成方法（B）：
  1. 逐月比较相邻两个月末快照；
  2. 两份名单完全相同 → 这个月每个交易日都用这份名单；
  3. 两份名单不同 → 查中证公告，找到正式生效日，生效日前用旧名单，生效日起用新名单；
  4. 查不到生效日 → 这一段标为“未核实”，**不得**用月末名单向前或向后猜。
- 每次调整都要记录：调整前后名单、生效日、来源、核验状态。
- **未核实的日期不得进入事件研究**，报告中要披露排除了哪些区间。
- 核验结果至少输出：已核实调整数 / 应核实调整数；每个调仓日日频名单与月末快照是否一致；有没有缺名单的交易日；成分数量异常的日期。

**未定的细节**：读取函数名、核验记录的文件格式，见 O4。

### R5 缺失月份：一律跳过，醒目报告

**规则**
- 某个调仓日拿不到股票池（R6 定义的数据缺口）时，**一律跳过这个月**，继续运行。研究运行和正式运行都这样处理。
- 跳过**必须醒目报告**，不得静默：
  - 取数后打印覆盖汇总，C 的 `describe_coverage()` 输出格式如下：
    ```
    调仓日 2015-01-30 ~ 2017-12-29：应有 36 个，实际读取 35 个，跳过 1 个
    【注意】数据不齐全：下列 1 个调仓日没有股票池，后面的 IC、五分组都不含这些月份，结果不是全区间
      2016-05-31  incomplete_coverage  KeyError: 'Incomplete universe for 2016-05-31: 1/30 verified'
    ```
  - IC 统计表、五分组结果旁边必须注明“只用了 M / N 个调仓日”；
  - **正式报告必须写明覆盖情况**：应有、实际、跳过的调仓日个数，以及跳过的日期和原因（D 负责）；
  - 有缺口时，任何地方都**不得**写成“全区间”“数据齐全”。
- 被跳过的月份在累计净值中按缺期处理（R11），必须把应有的全部调仓日传给 `expected_dates`，让缺口显示出来。
- 代码：`collect_inputs(loader, ..., on_gap="skip")`，默认值就是 `"skip"`。`on_gap="raise"` 只保留为调试工具，**正式流程不得使用**。返回值中的 `coverage`（`n_expected`、`n_loaded`、`n_skipped`、`skipped`、`complete`）是报告覆盖情况的唯一来源。

### R6 数据缺口在代码中的识别

**规则**
- 只有两种情况算数据缺口：
  1. 该调仓日没有核实过的成分快照；
  2. 覆盖清单（`coverage.json`）把该月标为不完整。
- **B** 在 `src/data/loader.py` 中定义 `class DataGapError(KeyError)`，这两种情况都抛它。因为继承 `KeyError`，按 `KeyError` 捕获的旧代码不受影响。建议加一个属性 `kind`，取值 `"missing_snapshot"` / `"incomplete_coverage"`。
- 其他任何错误，包括 `ValueError`、普通 `KeyError`、读文件失败、`coverage.json` 缺字段，**都不是数据缺口**，不得被跳过，必须原样抛出。
- **过渡期**：B 加上 `DataGapError` 之前，两句报错文字的开头**不得修改**：
  - `No verified membership snapshot ...`
  - `Incomplete universe ...`

  C 现在按这两个开头识别（`factor_tools.UNIVERSE_GAP_KINDS`）。
- B 加上之后，C 改为按类型识别（`isinstance(exc, DataGapError)`），之后报错文字可以自由修改。B 改完后要在 `interfaces.md` 写明这个异常类型，并通知 C。

### R7 文件位置

| 内容 | 位置 | 维护者 |
| --- | --- | --- |
| 读取模块 | `src/data/loader.py` | B |
| 收益函数 | `src/data/returns.py` | B |
| 格式检查 | `src/common/schema.py` | B |
| 假数据 | `data/fake/` | B |
| 正式数据（读取模块的默认目录） | `data/processed/` | B |
| 因子工具 | `src/factors/factor_tools.py` | C |
| 因子工具演示 | `notebooks/factor_tools_walkthrough.ipynb` | C |

- Notebook 和脚本**不得**在电脑上自动搜索数据或读取模块，只用上表的固定位置。需要用别处的文件时，由使用者显式指定路径，并且必须打印实际用到的路径。
- 找不到文件时，必须给出清楚的提示，相关部分写明“未运行 / 未验证”，**不得**悄悄换用别的数据或别的读取模块。

---

## 四、因子处理与检验（C、D）

### R8 行业补缺

**规则**（每个调仓日、每个因子分别处理）
1. 股票有行业标签，且该行业当期能算出中位数 → 用**行业中位数**补；
2. 否则（没有标签，或该行业算不出中位数）→ 用**当期全体股票的中位数**补；
3. 全体中位数也算不出 → 保留 NaN，这只股票当期剔除（`process_panel(..., drop_missing=True)`）。

- 第 1、2 步的中位数**必须用补缺之前的原始值**计算，不得用已经补进去的值。
- 没有行业文件（`industry.parquet` 不存在）时：只用全体中位数补缺，中性化只对市值做（交接稿 §1.1.1）。
- **逐股记录补缺方式**（C 待补）：每只股票每个因子记录 `original`（原值，没补）、`industry_median`、`overall_median`、`dropped`（剔除）之一。记录放在处理日志里，**不加进** `factors_z.parquet` 的接口字段。

### R9 统计与分组的边界规则

| 子项 | 规则 |
| --- | --- |
| ddof | **全项目统一 ddof = 1**，包括横截面 z-score、ICIR、t 值、夏普、波动率 |
| 去极值 | 中位数 ± 3 × 1.4826 × MAD |
| MAD = 0 | 不截尾，保留原值，状态记 `mad_zero` |
| z-score 有效值少于 3 个 | 全部记 NaN，状态 `insufficient` |
| z-score 标准差 = 0（有效值全相同） | 有效股票的 z 值记 0，状态 `constant`；原本就缺失的仍是 NaN |
| RankIC | 有效配对少于 20 对 → NaN（`insufficient`）；因子值全相同 → NaN（`constant`） |
| 五分组分组 | 组号 = ⌈平均名次 × 5 ÷ N⌉；**因子值相同的股票必须分在同一组**；各组人数可以不同，不得为凑人数拆开相同值 |
| 不足 5 个有效值，或有任一组为空 | **该期五分组检验不可用**：该期所有组收益记 NaN，状态写明原因；在累计净值中按缺期处理（R11） |
| 完整方案 §8.4 的标准差算例 | 10%、−5%、15%、8%、2% 按 ddof=1 应为 **7.71%**，原文的 7.68% 有误，D 负责改正，测试按 7.71% 验收 |

**现状**：C 的代码 ddof=1、MAD=0、标准差=0、并列同组、RankIC 的处理都已符合。“任一组为空则整期不可用”还要补：现在只有空的那一组记 NaN。

### R10 五分组收益缺失

**规则**
- 组收益 = 组内**有完整持有期收益的股票**等权平均；缺失收益**不得**当 0。
- 每期每组必须输出：原始股票数 `n_total`、有效收益数 `n_valid`、覆盖率 `n_valid / n_total`。例：55 / 60 = 91.7%。
- 整组都没有有效收益 → 该组当期收益 NaN。
- **不设**覆盖率下限。以后要设，由 C 提出、组内确认后写进本稿。
- 退市股票：B 优先提供退市收益或退出价；拿不到就记 NaN 并记录原因，不得直接删掉了事。

**现状**：C 的 `quantile_returns()` 已剔除缺失、输出有效数、整组缺失记 NaN；还要补原始数和覆盖率。

### R11 累计净值缺期：分段累计

**规则**
- 某期收益缺失（NaN）→ 该期累计净值为 NaN，**不得**当 0，也不得跨过缺口继续连乘。
- 缺口之后第一个有效期**另起一段**：新的一段从 1 开始累计，即 ∏(1 + r)。
- 开头缺失：从第一个有效期开始第 1 段。结尾缺失：结尾记 NaN，不另起段。
- 必须输出每一期的段号（缺失期为 NaN）和状态（`ok` / `missing`），以及每组的缺口汇总。
- 必须把应有的全部调仓日传给 `expected_dates`，让上游整月缺失（R5）也显示为缺口。
- **作图（D）**：曲线在缺口处断开，并标出断点；不同段不得连成一条线。

**例子**：三期收益 10%、缺失、10% → 累计净值 1.10、NaN、1.10；段号 1、NaN、2。

**代码变化（C）**：`cumulative_returns()` 的默认行为从“跨过缺口继续连乘”改为分段累计。C 交付时附迁移说明和手算测试，覆盖连续、开头缺失、中间缺失、连续缺失、恢复、结尾缺失这几种情况。

**适用范围**：本条用于五分组累计净值。是否同样用于策略净值，见 O3。

---

## 五、工程与测试

### R12 表的唯一键与排序

- 每张表按“一行代表什么”定义唯一键，**不再**一律用 `(date, code)`。
- B 在 `src/common/schema.py` 中维护一张总表，检查每张表的必需字段、唯一键、排序：

| 文件 | 唯一键 = 排序键 | 生产者 |
| --- | --- | --- |
| `calendar.parquet` | `date` | B |
| `hs300_members.parquet` | `date, code` | B |
| `membership_daily.parquet` | `date, code` | B |
| `universe.parquet` | `date, code` | B |
| `daily.parquet` | `date, code` | B |
| `index.parquet` | `date` | B |
| `tradable.parquet` | `date, code` | B |
| `industry.parquet` | `date, code` | B |
| `timing.parquet` | `date` | D |
| `regime.parquet` | `date` | D |
| `overheat_daily.parquet` | `date, code` | A |
| `overheat_flags.parquet` | `date, code` | A |
| `factors_raw.parquet` | `date, code` | C |
| `factors_z.parquet` | `date, code` | C |
| `ic.parquet` | `date, factor` | C |
| `factor_weights.parquet` | `date, method, factor` | C |
| `scores.parquet` | `date, method, code` | C |
| `selection.parquet` | `date, method, filter_on, code` | C |
| `nav.csv` | `date` | A |
| `positions.csv` | `date, code` | A |
| `trades.csv` | `date, trade_id`（**新增字段 `trade_id`**，同一天同一只股票可能有多笔成交） | A |
| `unfilled.csv` | `date, order_id`（**新增字段 `order_id`**） | A |
| `metrics.json`、`config.yaml` | 不是行式表，不适用 | D、A |

- 示意：
  ```python
  UNIQUE_KEYS = {
      "daily": ["date", "code"],
      "ic": ["date", "factor"],
      "factor_weights": ["date", "method", "factor"],
      "scores": ["date", "method", "code"],
      "selection": ["date", "method", "filter_on", "code"],
      # ……其余按上表
  }
  ```
- **测试必须两个方向都有**：
  1. 同一天同一只股票、`method` 或 `filter_on` 不同的多条记录，检查必须**通过**；
  2. 复合唯一键真的重复，检查必须**报错**。
- 跨模块的字段变更（例如 A 新增 `trade_id`、`order_id`）必须同步更新 `interfaces.md` 和 `schema.py`。

### R13 测试分层：30 只与 50 只

- **基础测试**：30 只假股票（交接稿 §1.9.1），用于检查读取、字段、类型、缺失、停牌、涨跌停、ST、成分调出、交易日历、单元测试和基础 CI。不要求选出 50 只。
- **完整集成测试**：
  - B 给假数据生成器加股票数量参数（例如 `--n-stocks`），两层测试用同一个生成器，只是数量不同；
  - 股票数不预先拍定：先生成，统计每个测试调仓日经过全部过滤后的候选数，**每个测试调仓日至少 70 只**，不够就加；
  - 验证排名、过热过滤、缓冲递补，最后选出 50 只，数量、权重、总仓位都符合正式策略。
- **配置分开**：`n_hold=10` 这类小配置只能出现在测试配置里；正式 `config.yaml` 保持 `n_hold: 50`、`buffer_rank: 70`，**不得**因为测试数据不够而改小。
- **边界测试（必须有）**：候选 ≥ 70 → 正常；正好 50 → 正常选出 50 只；只有 49 → **必须明确报错**，不得悄悄改成选 49 只，也不得纳入不合格的股票。

---

