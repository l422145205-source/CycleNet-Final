"""第 3 步的全部实验。用法：python run_step3.py ett|electricity [进程数]；已完成的运行会跳过。"""
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import torch

from fast_cyclenet import CYCLE, HERE, train

OUT = HERE.parent / "results/step3/runs"
ETT = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]


def ett_jobs():
    jobs = []
    # 1 周期长度选错、去掉周期表（论文表 6）
    for d in ["ETTh1", "ETTm1"]:
        for W in [24, 96, 144, 168, None]:
            jobs += [dict(name=d, W=W, seed=s) for s in (2024, 2025, 2026)]
    # 2 输入长度与周期长度的关系（自己提出的推断）
    for d, Ls in [("ETTh1", [12, 24, 48, 96, 192]), ("ETTm1", [24, 48, 96, 192, 336])]:
        for L in Ls:
            jobs += [dict(name=d, W=W, L=L, seed=s) for W in (CYCLE[d], None) for s in (2024, 2025, 2026)]
    # 3 主结果（论文表 7）：线性版 3 个种子；MLP 版在小时级上 3 个、15 分钟级上 1 个
    for d in ETT:
        for kind in ["linear", "mlp"]:
            for H in [96, 192, 336, 720]:
                jobs += [dict(name=d, W=CYCLE[d], kind=kind, H=H, seed=s)
                         for s in ((2024, 2025, 2026) if d.startswith("ETTh") or kind == "linear" else (2024,))]
    return [j for i, j in enumerate(jobs) if j not in jobs[:i]]


def electricity_jobs():
    return [dict(name="Electricity", W=W, L=L, seed=2024)
            for L, W in [(96, 168), (96, None), (336, 168), (336, None), (96, 24)]]


def work(job):
    torch.set_num_threads(1)
    lr = 0.005 if job["name"] == "Electricity" and job.get("L", 96) == 336 else None   # 官方 L=336 脚本的学习率
    return train(**job, lr=lr, out=OUT)


if __name__ == "__main__":
    jobs = ett_jobs() if sys.argv[1] == "ett" else electricity_jobs()
    print(len(jobs), "runs", flush=True)
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for _ in pool.imap_unordered(work, jobs):
            pass
    print("ALL DONE", flush=True)
