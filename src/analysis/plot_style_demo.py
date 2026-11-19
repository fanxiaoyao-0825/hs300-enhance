"""plot_style 样例图（随机数据，只看样式，不看数字）。

    python -m src.analysis.plot_style_demo --context report --out results/style_demo
    python -m src.analysis.plot_style_demo --context ppt    --out results/style_demo_ppt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

try:
    from src.analysis import plot_style as ps
except ImportError:  # 单独放在一个文件夹里运行时
    import plot_style as ps


def fake_data(seed: int = 7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-01", "2026-10-30")
    n = len(days)
    bench_ret = rng.normal(0.0002, 0.013, n)
    strat_ret = bench_ret * 0.85 + rng.normal(0.00025, 0.004, n)
    bench = pd.Series(np.cumprod(1 + bench_ret), days)
    nav = pd.Series(np.cumprod(1 + strat_ret), days)

    rebal = pd.Series(days, index=days).groupby(days.to_period("M")).last().values
    rebal = pd.DatetimeIndex(rebal)
    states = rng.choice(["up", "range", "risk"], size=len(rebal), p=[0.4, 0.4, 0.2])
    # 让状态有持续性
    for i in range(1, len(states)):
        if rng.random() < 0.6:
            states[i] = states[i - 1]
    regime = pd.DataFrame({"date": rebal, "regime": states})

    # 档位：大约每 40 个交易日可能变一次
    levels = [1.0, 0.6, 0.3]
    pos = np.empty(n)
    cur = 1.0
    for i in range(n):
        if i % 40 == 0 and rng.random() < 0.5:
            cur = levels[rng.integers(3)]
        pos[i] = cur
    position = pd.Series(pos, days)
    return days, nav, bench, regime, position, rebal, rng


def main(context: str, out: str) -> None:
    ps.apply(context)
    days, nav, bench, regime, position, rebal, rng = fake_data()

    # 1 净值图
    fig, ax = ps.figure("full")
    ps.nav_chart(ax, nav, bench, regime=regime, position=position, strategy_label="V6 完整策略")
    ps.save(fig, f"{out}/01_nav")

    # 2 回撤
    fig, ax = ps.figure("full")
    ps.drawdown_chart(ax, nav, bench)
    ps.save(fig, f"{out}/02_drawdown")

    # 3 分年度超额（红涨绿跌）
    yearly = (nav.resample("YE").last().pct_change().fillna(nav.resample("YE").last().iloc[0] - 1)
              - bench.resample("YE").last().pct_change().fillna(bench.resample("YE").last().iloc[0] - 1))
    yearly.iloc[3] = -0.031
    fig, ax = ps.figure("full")
    x = yearly.index.year.astype(str)
    bars = ax.bar(x, yearly.values, color=ps.signed_colors(yearly.values), width=0.62)
    ps.zero_line(ax)
    ps.pct_axis(ax)
    for b, v in zip(bars, yearly.values):
        ax.annotate(f"{v:+.1%}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3 if v >= 0 else -3),
                    textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=ps.FONT_SIZES[context]["small"], color=ps.TEXT_2)
    ax.grid(False)
    ax.set_ylabel("年度超额收益")
    ax.margins(y=0.15)
    ps.save(fig, f"{out}/03_yearly_excess")

    # 4 IC 时序：五个因子各一格（小多图，不叠在一张里）
    factors = list(ps.FACTOR_COLORS)
    ic = pd.DataFrame(rng.normal([0.03, 0.025, 0.01, 0.035, 0.02], 0.08, (len(rebal), 5)),
                      index=rebal, columns=factors)
    fig, axes = ps.figure("tall", nrows=5, ncols=1, sharex=True)
    for ax, f in zip(axes, factors):
        c = ps.FACTOR_COLORS[f]
        ax.bar(ic.index, ic[f], width=20, color=c, alpha=0.35)
        ax.plot(ic.index, ic[f].rolling(12).mean(), color=c, lw=ps.lw_main())
        ps.zero_line(ax)
        ax.set_ylabel(f, rotation=0, ha="right", va="center", color=ps.TEXT)
        ax.set_ylim(-0.25, 0.25)
        ax.yaxis.set_major_locator(ps.mticker.MultipleLocator(0.2))
    ps.year_axis(axes[-1])
    axes[0].annotate("柱 = 月度 RankIC，线 = 12 个月均值", xy=(1, 1.05), xycoords="axes fraction",
                     ha="right", va="bottom", color=ps.TEXT_2, fontsize=ps.FONT_SIZES[context]["small"])
    ps.save(fig, f"{out}/04_ic_series")

    # 5 五分组累计收益
    fig, ax = ps.figure("half")
    m = len(rebal)
    ends = []
    for q in range(5):
        r = rng.normal(-0.004 + 0.003 * q, 0.035, m)
        cum = pd.Series(np.cumprod(1 + r), rebal)
        ax.plot(cum.index, cum, color=ps.QUANTILE_COLORS[q], lw=ps.lw_ref())
        ends.append((cum.index[-1], cum.iloc[-1], f"Q{q + 1}", ps.QUANTILE_COLORS[q]))
    ps.label_line_ends(ax, ends)
    ps.year_axis(ax, every=2)
    ax.set_ylabel("累计净值")
    ps.save(fig, f"{out}/05_quantiles")

    # 6 因子相关性
    fig, ax = ps.figure("half")
    a = rng.normal(size=(200, 5))
    a[:, 1] += 0.7 * a[:, 0]
    a[:, 4] -= 0.4 * a[:, 2]
    corr = pd.DataFrame(a, columns=factors).corr()
    im = ax.imshow(corr.values, cmap=ps.CMAP_DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(5), factors, rotation=45)
    ax.set_yticks(range(5), factors)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(5):
        for j in range(5):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else ps.TEXT, fontsize=ps.FONT_SIZES[context]["small"])
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.outline.set_visible(False)
    ps.save(fig, f"{out}/06_corr")

    # 7 V3 vs V3′ 因子权重（创新①）
    w3 = pd.DataFrame(rng.dirichlet(np.ones(5) * 3, len(rebal)), index=rebal, columns=factors)
    w3p = (w3 * 0.5 + 0.2 * 0.5)
    fig, axes = ps.figure("full", nrows=1, ncols=2, sharey=True)
    for ax, w, name in zip(axes, [w3, w3p], ["V3 IC 加权", "V3′ 条件 IC 收缩（创新①）"]):
        ax.stackplot(w.index, w.T.values, colors=[ps.FACTOR_COLORS[f] for f in factors],
                     labels=factors, alpha=ps.FILL_ALPHA, edgecolor="white", linewidth=0.6)
        ax.grid(False)  # 半透明面积会透出网格线
        ax.set_title(name, color=ps.ACCENT if "′" in name else ps.TEXT)
        ps.year_axis(ax, every=2)
        ps.pct_axis(ax)
        ax.set_ylim(0, 1)
        ax.set_xlim(w.index[0], w.index[-1])
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(1.01, 1), ncol=1)  # 与堆叠顺序一致
    ps.save(fig, f"{out}/07_weights_v3")

    # 8 V0–V6 对照：只突出要讲的
    names = ["V0", "V1", "V2", "V3", "V4", "V5", "V6"]
    colors = ps.highlight(names, focus=["V6"], accent=None)
    colors["V0"] = ps.NEUTRAL
    fig, ax = ps.figure("full")
    ends = []
    for i, n in enumerate(names):
        r = bench.pct_change().fillna(0) * 0.9 + rng.normal(0.00004 * i, 0.003, len(days))
        cum = (1 + r).cumprod()
        lw = ps.lw_main() if n == "V6" else ps.lw_ref() if n == "V0" else ps._lw(1.0)
        ax.plot(cum.index, cum, color=colors[n], lw=lw, zorder=4 if n == "V6" else 3)
        ends.append((cum.index[-1], cum.iloc[-1], n, colors[n]))
    ps.label_line_ends(ax, ends)
    ps.year_axis(ax)
    ps.mark_oos(ax)
    ax.set_xlim(days[0], days[-1])
    ax.set_ylabel("净值（起点 = 1）")
    ps.save(fig, f"{out}/08_ablation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--context", default="report", choices=["report", "ppt"])
    p.add_argument("--out", default="results/style_demo")
    a = p.parse_args()
    main(a.context, a.out)
