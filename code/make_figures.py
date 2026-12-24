"""根据 results/ 中的结果生成报告插图。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from fast_cyclenet import HERE, load_data
from online_cycle import cycle_shapes

RES, FIG = HERE.parent / "results", HERE.parent / "report/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"CycleNet": "#257de0", "改进版": "#f47230", "线性模型": "#00b894", "近期周期平均": "#f2a600"}
MARK = {"CycleNet": "o", "改进版": "s", "线性模型": "^", "近期周期平均": "D"}
plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei"], "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})


def runs():
    rows = [json.loads(p.read_text()) for p in (RES / "step3/runs").glob("*.json")]
    return pd.DataFrame(rows).drop(columns="history")


def fig_window():
    d = runs().query("model == 'linear' and horizon == 96")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1))
    for ax, name, W in [(axes[0], "ETTh1", 24), (axes[1], "ETTm1", 96)]:
        s = d[d.dataset == name]
        for label, sel in [("线性模型", s.W.isna()), ("CycleNet", s.W == W)]:
            g = s[sel].groupby("L").mse.mean()
            ax.plot(range(len(g)), g, color=COLOR[label], marker=MARK[label], lw=2, ms=6,
                    label=label if label == "CycleNet" else "去掉周期表")
        ax.set_xticks(range(len(g)), g.index)
        i = list(g.index).index(W)
        ax.axvline(i, color=MUTED, lw=1, ls="--")
        ax.text(i + 0.06, ax.get_ylim()[1], f"L = W = {W}", color=MUTED, va="top", fontsize=9)
        ax.set(title=f"{name}（W={W}）", xlabel="输入长度 L", ylabel="测试 MSE")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1, 0.85))
    fig.tight_layout()
    fig.savefig(FIG / "fig2_window.png")


def fig_drift():
    x, b = load_data("ETTm1")
    z = cycle_shapes(x, 96)
    k0, k1 = b[0][1] // 96, b[2][0] // 96
    tr, te = z[:k0].mean(0).numpy(), z[k1:b[2][1] // 96].mean(0).numpy()
    names = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    gap = np.sqrt(((tr - te) ** 2).mean(0))
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
    for ax, c, note in [(axes[0], gap.argmin(), "变化最小"), (axes[1], gap.argmax(), "变化最大")]:
        h = np.arange(96) / 4
        ax.plot(h, tr[:, c], color=COLOR["CycleNet"], lw=2, label="训练段平均")
        ax.plot(h, te[:, c], color=COLOR["改进版"], lw=2, ls="--", label="测试段平均")
        ax.set(title=f"{names[c]}（7 个变量中{note}）", xlabel="一天中的小时", xticks=range(0, 25, 6))
    axes[0].set_ylabel("归一化后的日周期形状")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_drift.png")
    print("shape gap", dict(zip(names, gap.round(3))))


def fig_online():
    d = pd.read_csv(RES / "step4/online_results.csv").query("L == 96 and dataset != 'Electricity'")
    p = d.pivot_table(index=["dataset", "horizon"], columns="method", values="mse")
    change = (p["改进版"] / p["CycleNet"] - 1) * 100
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.7), sharey=True)
    for ax, (name, g) in zip(axes, change.groupby(level=0)):
        bars = ax.bar(range(4), g, width=0.6, color=COLOR["改进版"])
        for r, v in zip(bars, g):
            ax.annotate(f"{v:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0"), (r.get_x() + 0.3, v), xytext=(0, 3 if v >= 0 else -11),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(4), g.index.get_level_values(1))
        ax.set(title=name, xlabel="预测长度")
        ax.grid(axis="x", visible=False)
    lo, hi = min(change.min(), 0), max(change.max(), 0)
    axes[0].set_ylim(lo - 1.2, hi + 1.2)
    axes[0].set_ylabel("MSE 变化（%）")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_online.png")


def fig_synthetic():
    rows = json.loads((RES / "step5/synthetic.json").read_text())
    d = pd.DataFrame([dict(kind=r["kind"], strength=r["strength"], method=m, mse=v["mse"])
                      for r in rows for m, v in r["results"].items()])
    g = d.groupby(["kind", "method", "strength"]).mse.mean()
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2), sharey=True)
    for ax, kind, title, xl in zip(axes, ["shape", "phase", "outlier"], ["形状漂移", "相位漂移", "异常值（形状漂移 0.5）"],
                                   ["测试段末尾的漂移强度", "测试段末尾的相位偏移（步）", "异常值比例"]):
        for m in COLOR:
            s = g[kind][m]
            ax.plot(s.index, s, color=COLOR[m], marker=MARK[m], lw=2, ms=5.5,
                    label="去掉周期表" if m == "线性模型" else m)
        ax.set(title=title, xlabel=xl)
    axes[0].set_ylim(0, g.max() * 1.05)
    axes[2].set_xticks([0, 0.02, 0.05, 0.1])
    axes[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylabel("测试 MSE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(FIG / "fig5_synthetic.png")


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:] or ["window", "drift", "online", "synthetic"]:
        globals()[f"fig_{f}"]()
