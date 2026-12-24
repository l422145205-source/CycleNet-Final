"""从 results/ 生成报告中的全部表格和数字，填入 report/*.md，再用 pandoc 生成 Word。"""
import json
import re
import subprocess

import pandas as pd

from fast_cyclenet import CYCLE, HERE

RES, REP = HERE.parent / "results", HERE.parent / "report"
ETT = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
# 论文表 7（L=96）：数据集 -> 预测长度 -> 线性版 MSE, MAE, MLP 版 MSE, MAE
PAPER = {
    "ETTh1": {96: (.378, .391, .375, .395), 192: (.426, .419, .436, .428), 336: (.464, .439, .496, .455), 720: (.461, .460, .520, .484)},
    "ETTh2": {96: (.285, .335, .298, .344), 192: (.373, .391, .372, .396), 336: (.421, .433, .431, .439), 720: (.453, .458, .450, .458)},
    "ETTm1": {96: (.325, .363, .319, .360), 192: (.366, .382, .360, .381), 336: (.396, .401, .389, .403), 720: (.457, .433, .447, .441)},
    "ETTm2": {96: (.166, .248, .163, .246), 192: (.233, .291, .229, .290), 336: (.293, .330, .284, .327), 720: (.395, .389, .389, .391)}}
# 论文表 6（线性版，H=96）的 MSE
PAPER_W = {"ETTh1": {24: .377, 96: .383, 144: .384, 168: .395, 0: .384}, "ETTm1": {24: .348, 96: .325, 144: .340, 168: .350, 0: .351}}


def table(head, rows):
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] + ["---:"] * (len(head) - 1), *rows]])


runs = pd.DataFrame([json.loads(p.read_text()) for p in (RES / "step3/runs").glob("*.json")])
runs["W"] = runs.W.fillna(0).astype(int)
online = pd.read_csv(RES / "step4/online_results.csv")
syn = pd.DataFrame([dict(kind=r["kind"], s=r["strength"], m=m, mse=v["mse"]) for r in json.loads((RES / "step5/synthetic.json").read_text())
                    for m, v in r["results"].items()]).pivot_table(index=["kind", "s"], columns="m", values="mse")
T, V = {}, {}

main = runs[(runs.L == 96) & (runs.W == runs.dataset.map(CYCLE)) & runs.dataset.isin(ETT)]
mean = main.groupby(["dataset", "horizon", "model"])[["mse", "mae"]].mean()
rows, gaps = [], []
for d in ETT:
    for h in (96, 192, 336, 720):
        a, b, p = mean.loc[(d, h, "linear")], mean.loc[(d, h, "mlp")], PAPER[d][h]
        gaps += [abs(a.mse / p[0] - 1) * 100, abs(b.mse / p[2] - 1) * 100]
        rows.append([d, h, f"{a.mse:.3f} / {p[0]:.3f}", f"{a.mae:.3f} / {p[1]:.3f}", f"{b.mse:.3f} / {p[2]:.3f}", f"{b.mae:.3f} / {p[3]:.3f}"])
T["MAIN"] = table(["数据集", "H", "线性版 MSE", "线性版 MAE", "MLP 版 MSE", "MLP 版 MAE"], rows)
V["MAINGAP"], V["NMAIN"] = f"{max(gaps):.1f}", len(main)

s = runs[(runs.L == 96) & (runs.horizon == 96) & (runs.model == "linear")].groupby(["dataset", "W"]).mse.mean()
T["WLEN"] = table(["数据集", "W=24", "W=96", "W=144", "W=168", "去掉周期表"],
                  [[d + who] + [f"{f(d, w):.3f}" for w in (24, 96, 144, 168, 0)] for d in ("ETTh1", "ETTm1")
                   for who, f in ((" 复现", lambda d, w: s[d, w]), (" 论文", lambda d, w: PAPER_W[d][w]))])

s = runs[(runs.horizon == 96) & (runs.model == "linear")].groupby(["dataset", "L", "W"]).mse.mean()
rows = []
for d in ("ETTh1", "ETTm1", "Electricity"):
    for L in sorted({k[1] for k in s.index if k[0] == d}):
        if (d, L, 0) in s.index and (d, L, CYCLE[d]) in s.index:
            a, b = s[d, L, 0], s[d, L, CYCLE[d]]
            rel = "短于周期" if L < CYCLE[d] else "等于周期" if L == CYCLE[d] else "长于周期"
            rows.append([d, CYCLE[d], L, rel, f"{a:.3f}", f"{b:.3f}", f"{(1 - b / a) * 100:.1f}%"])
            V[f"GAIN_{d}_{L}"] = f"{(1 - b / a) * 100:.1f}"
T["WINDOW"] = table(["数据集", "W", "输入长度 L", "L 与 W", "去掉周期表", "CycleNet", "MSE 降幅"], rows)
if ("Electricity", 96, 24) in s.index:
    V["ECL24"] = f"{s['Electricity', 96, 24]:.3f}"

g = online.groupby(["dataset", "L", "horizon", "method"])[["mse", "mae"]].mean().unstack("method")
rows = []
for (d, L, h), r in g.iterrows():
    if L == 96 or d == "Electricity":
        m = r["mse"]
        rows.append([d if L == 96 else f"{d}（L={L}）", h, f"{m['CycleNet']:.3f}", f"{m['改进版']:.3f}", f"{(m['改进版'] / m['CycleNet'] - 1) * 100:+.1f}%",
                     f"{(r['mae']['改进版'] / r['mae']['CycleNet'] - 1) * 100:+.1f}%", f"{m['近期周期平均']:.3f}"])
T["ONLINE"] = table(["数据集", "H", "CycleNet", "改进版", "MSE 变化", "MAE 变化", "近期周期平均"], rows)
e = g[(g.index.get_level_values("L") == 96) & (g.index.get_level_values("dataset") != "Electricity")]["mse"]
rel = e.div(e["CycleNet"], axis=0).sub(1).mul(100)
V["ONLINE_WIN"], V["ONLINE_N"] = int((rel["改进版"] < 0).sum()), len(rel)
abl = rel.groupby(level=0).mean()
T["ABL"] = table(["数据集", "改进版", "去掉截断", "固定 γ=1"],
                 [[d] + [f"{abl.loc[d, m]:+.1f}%" for m in ("改进版", "去掉截断", "固定 gamma=1")] for d in ETT])
pair = online[(online.L == 96) & online.dataset.isin(ETT)].pivot_table(index=["dataset", "horizon", "seed"], columns="method", values="mse")
pair = (pair["改进版"] / pair["CycleNet"] - 1) * 100
V["PAIR"] = pair.groupby(level=[0, 1]).agg(["min", "max", "count"]).round(2)
lm = g.xs("ETTm1").xs(96, level="horizon")["mse"]
T["ONLINE_L"] = table(["输入长度 L", "CycleNet", "改进版", "MSE 变化"],
                      [[L, f"{r['CycleNet']:.3f}", f"{r['改进版']:.3f}", f"{(r['改进版'] / r['CycleNet'] - 1) * 100:+.1f}%"] for L, r in lm.iterrows()])

names = {"shape": "形状漂移", "phase": "相位漂移", "outlier": "异常值"}
T["SYN"] = table(["实验", "强度", "去掉周期表", "CycleNet", "改进版", "去掉截断", "近期周期平均"],
                 [[names[k], f"{v:.0%}" if k == "outlier" else f"{v:g}"] + [f"{r[m]:.3f}" for m in ("线性模型", "CycleNet", "改进版", "去掉截断", "近期周期平均")]
                  for k in names for v, r in syn.loc[k].iterrows()])


if __name__ == "__main__":
    text = "\n\n".join((REP / f).read_text() for f in ("part1.md", "part2.md", "refs.md"))
    text = text.replace("@@ABSTRACT@@", (REP / "abstract.md").read_text().strip())
    text = re.sub(r"@@(\w+)@@", lambda m: str(T.get(m[1], V.get(m[1], f"缺失:{m[1]}"))), text)
    text = text.replace("-0.0%", "0.0%").replace("+0.0%", "0.0%")
    assert "缺失:" not in text, re.findall(r"缺失:\w+", text)
    text = re.sub(r"^(表 \d　.*)$", r'::: {custom-style="Table Caption"}\n\1\n:::', text, flags=re.M)
    (REP / "报告.md").write_text(text)
    subprocess.run(["pandoc", "报告.md", "-o", "报告.docx", "--reference-doc", "reference.docx", "-f", "markdown+implicit_figures", "--columns", "1000"], cwd=REP, check=True)
