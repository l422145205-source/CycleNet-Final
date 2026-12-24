"""第 4 步：把在线周期校准用到第 3 步训练好的线性版模型上。用法：python run_step4.py 进程数"""
import csv
import json
import multiprocessing as mp
import sys

import torch

from fast_cyclenet import CYCLE, HERE, CycleNet, load_data
from online_cycle import compare

RUNS, OUT = HERE.parent / "results/step3/runs", HERE.parent / "results/step4"


def work(job):
    name, L, H, seed = job
    torch.set_num_threads(1)
    path = RUNS / f"{name}_linear_L{L}_H{H}_W{CYCLE[name]}_seed{seed}.pth"
    cache = OUT / "runs" / f"{path.stem}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    x, borders = load_data(name)
    model = CycleNet(L, H, x.shape[1], CYCLE[name])
    model.load_state_dict(torch.load(path))
    rows = [dict(dataset=name, L=L, horizon=H, seed=seed, method=k, **{a: float(b) for a, b in v.items()})
            for k, v in compare(model, x, borders).items()]
    expect = json.loads(path.with_suffix(".json").read_text())["mse"]
    assert abs(rows[0]["mse"] - expect) < 1e-5, "gamma=0 应与原模型完全一致"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, ensure_ascii=False))
    print(job, {r["method"]: round(r["mse"], 4) for r in rows}, flush=True)
    return rows


if __name__ == "__main__":
    jobs = [(d, 96, H, s) for d in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"] for H in (96, 192, 336, 720)
            for s in (2024, 2025, 2026)]
    jobs += [("ETTm1", L, 96, s) for L in (24, 48, 192, 336) for s in (2024, 2025, 2026)]
    jobs += [("Electricity", L, 96, 2024) for L in (96, 336)]
    jobs = [j for j in jobs if (RUNS / f"{j[0]}_linear_L{j[1]}_H{j[2]}_W{CYCLE[j[0]]}_seed{j[3]}.json").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = [r for rs in pool.imap(work, jobs) for r in rs]
    keys = ["dataset", "L", "horizon", "seed", "method", "mse", "mae", "val", "alpha", "kappa", "gamma", "k"]
    with open(OUT / "online_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(len(jobs), "models done")
