"""把 runs.csv 与官方逐次结果、论文表 7 数值核对，输出 comparison.csv。"""
import re
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent / "CycleNet_official"
# 论文表 7，CycleNet/Linear，L=96：(MSE, MAE)
PAPER = {("ETTh1", "linear", 96): (0.378, 0.391), ("ETTh1", "linear", 192): (0.426, 0.419),
         ("ETTh1", "linear", 336): (0.464, 0.439), ("ETTh1", "linear", 720): (0.461, 0.460)}

out = Path(sys.argv[1])
ours = pd.read_csv(out / "runs.csv")
found = re.findall(r"^(\w+?)_96_(\d+)_CycleNet_\w+?_ftM_sl96_pl\d+_cycle\d+_(\w+)_seed(\d+)\s*\n"
                   r"mse:([\d.]+), mae:([\d.]+)", (CODE / "result.txt").read_text(), re.M)
official = pd.DataFrame(found, columns=["dataset", "horizon", "model", "seed", "mse_official", "mae_official"])
official = official.astype({"horizon": int, "seed": int, "mse_official": float, "mae_official": float})
m = ours.merge(official, on=["dataset", "model", "horizon", "seed"], how="left", validate="1:1")
assert m.mse_official.notna().all(), "有运行找不到对应的官方结果"
m["abs_diff"] = (m.mse - m.mse_official).abs()
g = m.groupby(["dataset", "model", "horizon"]).agg(
    seeds=("seed", "count"), mse=("mse", "mean"), mse_std=("mse", "std"), mae=("mae", "mean"),
    mse_official=("mse_official", "mean"), max_seed_diff=("abs_diff", "max")).reset_index()
for i, name in enumerate(("paper_mse", "paper_mae")):
    g[name] = [PAPER[(r.dataset, r.model, r.horizon)][i] for r in g.itertuples()]
g["mse_gap_pct"] = (g.mse / g.paper_mse - 1) * 100
g.to_csv(out / "comparison.csv", index=False)
print(g.to_string())
print(m[["horizon", "seed", "mse", "mse_official", "abs_diff", "epochs", "seconds"]].to_string())
