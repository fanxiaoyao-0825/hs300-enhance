"""src/analysis/plot_style.py —— 全组统一图表样式（成员 C）

用法（所有作图代码开头两行）：

    from src.analysis import plot_style as ps
    ps.apply("report")            # 报告用图；做 PPT 用图时写 ps.apply("ppt")

    fig, ax = ps.figure("full")   # full / half / tall，尺寸随 apply 的场景变
    ax.plot(nav.index, nav, color=ps.STRATEGY, lw=ps.lw_main(), label="策略")   # 用 lw_main()，PPT 场景会自动加粗
    ...
    ps.save(fig, "results/V6_main/fig_nav")   # 同时存 png(300dpi) 和 svg

配色规则（改颜色之前先在群里说，并同步 PPT 模板）：
  1. 颜色跟着“对象”走，不跟着排名走：策略永远深蓝，基准永远灰，EP 永远蓝……
  2. 红绿只表示涨跌（A 股习惯：红涨绿跌）：收益/超额正负、加仓▲减仓▼。
     其他任何东西都不用红绿，避免误读。
  3. 橙色（强调色）只给“我们的创新/要讲的重点”：创新①条件 IC 收缩、创新②过热过滤、
     一张图里需要观众盯住的那一条。一张图最多一处橙色（PPT 页右上角的“创新①”标签不算）。
  4. 颜色不单独承担含义：涨跌配 ▲▼ 或 +/− 号，系列配图例或线尾文字标签。
  5. 线和点不透明；大面积色块（堆叠面积图、饼/环、大色块）颜色不变，
     加 alpha=FILL_ALPHA，否则整张图太重、抢标题的注意力。
  6. 图里不写标题（标题由报告图注 / PPT 页标题承担，PPT 标题就是结论）。

色值已用色弱模拟检验（OKLab ΔE，dataviz validate_palette）：五个因子色、三个加权方法色两两可分，
红/绿色弱下仍可区分（11-18 复核；方法色由“同色相深浅”改为“浅蓝 / 深蓝 / 橙”，见 METHOD_COLORS）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# 1. 颜色
# ---------------------------------------------------------------------------
# 基础色（PPT 模板用同一套）
PRIMARY = "#1F4E8C"   # 主色 · 深蓝：策略 / V6_main / PPT 标题与色块
ACCENT = "#E0661C"    # 强调色 · 橙：创新点、需要盯住的那条线、关键数字
NEUTRAL = "#8C8C8C"   # 中性灰：基准、对照组
LIGHT_GRAY = "#C9CDD2"  # 次要对照（如 V0–V5 中不讲的版本）
TINT = "#E8EEF6"      # 浅蓝灰：PPT 卡片底色、表格隔行

TEXT = "#222222"      # 正文
TEXT_2 = "#595959"    # 次要文字、坐标轴刻度
GRID = "#E6E6E6"      # 网格线
AXIS = "#8C8C8C"      # 坐标轴线
BG = "#FFFFFF"

# 语义别名（作图时优先用这些名字）
STRATEGY = PRIMARY
BENCHMARK = NEUTRAL

# 涨跌（只用于收益/超额正负、加减仓）
UP = "#D03B3B"        # 涨 / 正 / 加仓 ▲
DOWN = "#1A7F4B"      # 跌 / 负 / 减仓 ▼

# 市场状态（regime.parquet 的 regime 列）。背景浅色块 + 图例；震荡不着色。
REGIME_LABELS = {"up": "上行", "range": "震荡", "risk": "高波动"}
REGIME_FILL = {"up": "#C4DAF4", "range": None, "risk": "#F6C08F"}
REGIME_ALPHA = 0.55

# 五个因子（固定对应，任何图都一样）
FACTOR_COLORS = {
    "EP": "#256ABF",       # 蓝
    "BP": "#1A9E8F",       # 青
    "MOM": "#6250D6",      # 紫
    "REV": "#B07D00",      # 金
    "LowBeta": "#C2408A",  # 品红
}
CATEGORICAL = list(FACTOR_COLORS.values())  # 其他分类系列也按这个顺序取，不循环

# 大面积填充（堆叠面积图等）：颜色不变，只降低不透明度。
# 0.8 时相邻两块仍分得清（配合块与块之间的白色细线和图例）。
# 半透明的面积会透出背后的网格线，画堆叠面积图时请 ax.grid(False)。
FILL_ALPHA = 0.8

# 因子加权方法（factor_weights.parquet 的 method 列）
# 11-18 改：原来同一色相由浅到深（#A9B0B9 / #5F95D8 / 深蓝），校验不通过——
#   等权那条接近灰色，和基准（灰）混淆，且与 IC 加权色差 13.7 < 15，正常视力也难分。
#   现在：等权浅蓝、IC 加权主色深蓝、条件 IC = 创新① → 强调色橙（符合规则 3）。两两色差 ≥ 24。
#   浅蓝对白底对比度 2.9:1（略低于 3），画图时要配图例或线尾标签（label_line_ends）。
METHOD_COLORS = {"equal": "#5598E7", "ic": PRIMARY, "cond_ic": ACCENT}
METHOD_LABELS = {"equal": "等权", "ic": "IC 加权", "cond_ic": "条件 IC"}

# 五分组 Q1（最差）→ Q5（最好）：单色相蓝，由浅到深
QUANTILE_COLORS = ["#86B6EF", "#5598E7", "#2A78D6", "#1C5CAB", "#0D366B"]

# 连续色图
CMAP_SEQ = LinearSegmentedColormap.from_list("hs_seq", ["#F4F8FD", "#86B6EF", "#256ABF", "#0D366B"])
# 发散色图（相关系数等非涨跌的正负量）：蓝(−) — 灰 — 红(+)
CMAP_DIV = LinearSegmentedColormap.from_list("hs_div", ["#256ABF", "#9EC5F4", "#F0EFEC", "#F0A3A3", "#D03B3B"])




# 线宽
LW_MAIN = 1.5   # 策略
LW_REF = 1.1    # 基准、对照
LW_THIN = 0.9   # 其余

# ---------------------------------------------------------------------------
# 2. 尺寸与字号
# ---------------------------------------------------------------------------
# 图按“插进去的实际大小”出，插入时不要缩放，字号就是真实磅数。
# report：A4 正文宽约 15.5 cm；ppt：16:9 幻灯片（33.87 × 19.05 cm）标题下方的内容区。
SIZES = {
    "report": {"full": (6.1, 2.9), "half": (3.0, 2.4), "tall": (6.1, 4.2)},
    "ppt": {"full": (12.0, 5.0), "half": (5.8, 4.6), "tall": (12.0, 5.6)},
}
FONT_SIZES = {
    "report": {"base": 9, "small": 8},     # 正文五号≈10.5pt，图内 9pt
    "ppt": {"base": 16, "small": 13},      # 投影后最后一排也能看清
}

_CJK_FONTS = [
    "Microsoft YaHei",     # Windows（教室电脑）
    "PingFang SC",         # macOS
    "Hiragino Sans GB",
    "Noto Sans CJK SC",    # Linux
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "SimHei",
]

_context = "report"


def _available_cjk_fonts() -> list[str]:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    found = [f for f in _CJK_FONTS if f in installed]
    if not found:
        import warnings
        warnings.warn("没找到中文字体，图里的中文会显示成方框。请安装 微软雅黑 / 苹方 / Noto Sans CJK SC。")
    return found


def apply(context: str = "report") -> None:
    """设置全局样式。context = "report" 或 "ppt"。"""
    global _context
    if context not in SIZES:
        raise ValueError(f"context 只能是 {list(SIZES)}，收到 {context!r}")
    _context = context
    fs = FONT_SIZES[context]
    scale = fs["base"] / 9

    mpl.rcParams.update({
        # 字体
        "font.family": "sans-serif",
        "font.sans-serif": _available_cjk_fonts() + ["DejaVu Sans"],
        "axes.unicode_minus": False,          # 负号正常显示
        "mathtext.fontset": "dejavusans",
        "font.size": fs["base"],
        "axes.labelsize": fs["base"],
        "xtick.labelsize": fs["small"],
        "ytick.labelsize": fs["small"],
        "legend.fontsize": fs["small"],
        # 颜色
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": AXIS,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        # 轴与网格：只留左、下两条轴；横向浅网格
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8 * scale ** 0.5,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6 * scale ** 0.5,
        "axes.axisbelow": True,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "axes.titlesize": fs["base"],
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        # 线与点
        "lines.linewidth": LW_THIN * scale ** 0.5,
        "lines.markersize": 5 * scale ** 0.5,
        "patch.linewidth": 0,
        # 图例
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        # 输出
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "svg.fonttype": "none",
    })


def _lw(w: float) -> float:
    """线宽随场景放大（ppt 图更大，线也要粗一点）。"""
    return w * (FONT_SIZES[_context]["base"] / 9) ** 0.5


def lw_main() -> float:
    return _lw(LW_MAIN)


def lw_ref() -> float:
    return _lw(LW_REF)


def figure(size: str = "full", nrows: int = 1, ncols: int = 1, **kw):
    """按当前场景的标准尺寸建图。size = full / half / tall，或直接传 (宽, 高) 英寸。"""
    figsize = SIZES[_context][size] if isinstance(size, str) else size
    kw.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=figsize, **kw)


def save(fig, path: str | Path, formats: Iterable[str] = ("png", "svg")) -> None:
    """存成 png（插 Word / PPT 用）和 svg（需要再改时用）。path 不带扩展名。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.parent / f"{path.name}.{ext}")   # 不用 with_suffix：文件名里可能有小数点
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. 坐标轴辅助
# ---------------------------------------------------------------------------
def pct_axis(ax, axis: str = "y", decimals: int = 0) -> None:
    """把小数显示成百分比（0.012 → 1%）。数据本身一律存小数。"""
    fmt = mticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def year_axis(ax, every: int = 1) -> None:
    """日期轴只标年份。"""
    ax.xaxis.set_major_locator(mdates.YearLocator(every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0.01)


def zero_line(ax, axis: str = "y") -> None:
    (ax.axhline if axis == "y" else ax.axvline)(0, color=AXIS, lw=0.8, zorder=1)


def label_line_end(ax, x, y, text: str, color: str, dx: float = 6) -> None:
    """在线的最右端写名字（代替或补充图例）：端点一个同色圆点，文字用正文色。"""
    ax.plot([x], [y], "o", color=color, ms=_lw(4), zorder=6, clip_on=False)
    ax.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset points",
                va="center", ha="left", color=TEXT, fontsize=FONT_SIZES[_context]["small"],
                annotation_clip=False)


def label_line_ends(ax, items, min_gap_pt: float | None = None, dx: float = 6) -> None:
    """一次给多条线的末端写名字，自动上下错开避免重叠。
    items：[(x, y, 文字, 颜色), ...]"""
    if not items:
        return
    fs = FONT_SIZES[_context]["small"]
    gap = min_gap_pt or fs * 1.25
    ax.figure.canvas.draw()          # 先让 constrained_layout 定好坐标轴大小，否则错开的距离按旧尺寸算
    to_px = ax.transData.transform
    pts_per_px = 72 / ax.figure.dpi
    rows = []
    for x, y, t, c in items:
        xv = x if isinstance(x, (int, float, np.number)) else mdates.date2num(pd.Timestamp(x))
        px = to_px((xv, y))
        rows.append([px[1] * pts_per_px, x, y, t, c])
    rows.sort(key=lambda r: r[0])
    placed = []
    for r in rows:
        want = r[0]
        if placed and want - placed[-1] < gap:
            want = placed[-1] + gap
        placed.append(want)
    for p, (orig, x, y, t, c) in zip(placed, rows):
        ax.plot([x], [y], "o", color=c, ms=_lw(4), zorder=6, clip_on=False)
        ax.annotate(t, xy=(x, y), xytext=(dx, p - orig), textcoords="offset points",
                    va="center", ha="left", color=TEXT, fontsize=fs, annotation_clip=False)


def signed_colors(values) -> list[str]:
    """正值红、负值绿（A 股习惯）。用于年度超额、月度超额等柱状图。"""
    return [UP if v >= 0 else DOWN for v in np.asarray(values, dtype=float)]


def highlight(names: Iterable[str], focus: str | Iterable[str], focus_color: str = PRIMARY,
              accent: str | None = None) -> dict[str, str]:
    """对照组配色：要讲的那条用主色（创新用 accent=名字 标橙），其余浅灰。
    例：highlight(["V0",...,"V6"], focus="V6", accent="V3′")"""
    focus = {focus} if isinstance(focus, str) else set(focus)
    out = {}
    for n in names:
        if accent is not None and n == accent:
            out[n] = ACCENT
        elif n in focus:
            out[n] = focus_color
        else:
            out[n] = LIGHT_GRAY
    return out


# ---------------------------------------------------------------------------
# 4. 本项目专用标注
# ---------------------------------------------------------------------------
OOS_START = pd.Timestamp("2022-01-01")   # 与 configs/main.yaml 的 oos_start 一致


def mark_oos(ax, date=OOS_START, text: str = "样本外 →") -> None:
    """样本内 / 样本外分界线。"""
    date = pd.Timestamp(date)
    ax.axvline(date, color=TEXT_2, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.annotate(text, xy=(date, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", ha="left", color=TEXT_2,
                fontsize=FONT_SIZES[_context]["small"])


def shade_regimes(ax, regime: pd.DataFrame | pd.Series, end=None, legend: bool = True,
                  legend_loc: str = "upper left") -> list[Patch]:
    """按 regime.parquet 给背景着色。

    regime：长表（含 date、regime 两列）或 Series（index=调仓日，值=状态）。
    第 u 行的状态覆盖 [u, 下一个调仓日) —— 即该持有期开始时的状态（与 1.4 节口径一致）。
    end：最后一段画到哪天，默认取当前 x 轴右端。
    """
    if isinstance(regime, pd.DataFrame):
        s = regime.set_index("date")["regime"]
    else:
        s = regime
    s = s.sort_index()
    if end is None:
        end = mdates.num2date(ax.get_xlim()[1]).replace(tzinfo=None)
    starts = list(s.index)
    stops = starts[1:] + [pd.Timestamp(end)]
    ylim = ax.get_ylim()
    for a, b, r in zip(starts, stops, s.values):
        c = REGIME_FILL.get(r)
        if c:
            ax.axvspan(a, b, color=c, alpha=REGIME_ALPHA, lw=0, zorder=0)
    ax.set_ylim(ylim)
    handles = [Patch(facecolor=REGIME_FILL[k], alpha=REGIME_ALPHA, label=REGIME_LABELS[k])
               for k in ("up", "risk")]
    handles.append(Patch(facecolor=BG, edgecolor=AXIS, linewidth=0.6, label=REGIME_LABELS["range"]))
    if legend:
        ax.add_artist(ax.legend(handles=handles, loc=legend_loc, ncol=3, title=None))
    return handles


def mark_position_changes(ax, nav: pd.Series, position: pd.Series, size: float | None = None) -> None:
    """在策略净值线上标加减仓点：position 比前一天高 → 红▲，低 → 绿▼。

    position：timing.parquet 的 position 列（index = 交易日）。
    标在“决定日” t 上（t 日收盘决定，t+1 开盘执行），与 1.2 节口径一致。
    """
    pos = position.reindex(nav.index).ffill()
    d = pos.diff()
    ups = d[d > 0].index
    downs = d[d < 0].index
    s = size or (40 if _context == "report" else 110)
    kw = dict(s=s, zorder=5, edgecolors=BG, linewidths=0.8)
    ax.scatter(ups, nav.loc[ups] * 1.0, marker="^", color=UP, label="加仓", **kw)
    ax.scatter(downs, nav.loc[downs] * 1.0, marker="v", color=DOWN, label="减仓", **kw)


def nav_chart(ax, nav: pd.Series, bench: pd.Series, regime=None, position=None,
              strategy_label: str = "策略", bench_label: str = "沪深300 全收益") -> None:
    """标准净值图（方案 9.5 第 1 张图）：归一化到 1，可选状态着色和加减仓点。
    D 的 plot_nav 直接调用它即可。"""
    nav = nav / nav.iloc[0]
    bench = bench.reindex(nav.index).ffill()
    bench = bench / bench.iloc[0]
    ax.plot(bench.index, bench, color=BENCHMARK, lw=lw_ref(), label=bench_label, zorder=3)
    ax.plot(nav.index, nav, color=STRATEGY, lw=lw_main(), label=strategy_label, zorder=4)
    year_axis(ax)
    ax.set_xlim(nav.index[0], nav.index[-1])
    regime_handles = []
    if regime is not None:
        regime_handles = shade_regimes(ax, regime, end=nav.index[-1], legend=False)
    if position is not None:
        mark_position_changes(ax, nav, position)
    mark_oos(ax)
    ax.set_ylabel("净值（起点 = 1）")
    # 一个图例放在图上方：线和点一行，状态一行
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in [strategy_label, bench_label, "加仓", "减仓"] if x in l]
    h = [h[i] for i in order] + regime_handles
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4,
              columnspacing=1.2, handletextpad=0.5, borderaxespad=0)


def drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1


def drawdown_chart(ax, nav: pd.Series, bench: pd.Series | None = None) -> None:
    dd = drawdown(nav)
    ax.fill_between(dd.index, dd, 0, color=STRATEGY, alpha=0.22, lw=0, label="策略回撤")
    ax.plot(dd.index, dd, color=STRATEGY, lw=_lw(1.0))
    if bench is not None:
        bd = drawdown(bench.reindex(nav.index).ffill())
        ax.plot(bd.index, bd, color=BENCHMARK, lw=lw_ref(), label="基准回撤")
    pct_axis(ax)
    year_axis(ax)
    ax.set_xlim(nav.index[0], nav.index[-1])
    mark_oos(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0)


# 第一次 import 时按报告样式初始化，忘了调用 apply 也不会是 matplotlib 默认样式
apply("report")
