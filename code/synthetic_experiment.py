"""自己的实验：在已知真实周期的合成数据上，逐级加大漂移和异常值强度。

W=48、L=24：输入窗口短于周期，模型必须依靠周期表。
序列 = 周期 + 自相关噪声 + 随机游走的整体水平。漂移从训练段结束处开始线性增大，到测试段末尾达到设定强度。
"""
import json
import multiprocessing as mp
import sys

import numpy as np
import torch

from fast_cyclenet import HERE, Windows, train
from online_cycle import compare

W, L, H, D, T = 48, 24, 48, 7, 12000
OUT = HERE.parent / "results/step5"
SETTINGS = ([("shape", s) for s in (0, 0.25, 0.5, 0.75, 1.0)] +
            [("phase", s) for s in (0, 2, 4, 8, 12)] +
            [("outlier", s) for s in (0, 0.01, 0.02, 0.05, 0.1)])


def random_cycle(rng):
    k = np.arange(1, 4)
    amp, ph = rng.uniform(0.3, 1, (D, 3)) / k, rng.uniform(0, 2 * np.pi, (D, 3))

    def f(t):                                           # t: (T,) 或 (T, D)，单位为步
        t = np.broadcast_to(np.asarray(t, float).reshape(len(t), -1), (len(t), D))
        y = (amp * np.sin(2 * np.pi * t[..., None] * k / W + ph)).sum(-1)
        return y / np.sqrt((amp ** 2).sum(-1) / 2)      # 每个通道的周期方差为 1
    return f


def make(kind, strength, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    borders = [(0, int(T * .6)), (int(T * .6), int(T * .8)), (int(T * .8), T)]
    ramp = np.clip((t - borders[0][1]) / (T - borders[0][1]), 0, 1)
    f, g = random_cycle(rng), random_cycle(rng)
    shape = {"shape": strength, "outlier": 0.5}.get(kind, 0) * ramp
    shift = strength * ramp if kind == "phase" else 0 * ramp
    cyc = (1 - shape[:, None]) * f(t + shift) + shape[:, None] * g(t)
    noise = np.zeros((T, D))
    eps = rng.normal(0, 0.3 * np.sqrt(1 - 0.9 ** 2), (T, D))
    for i in range(1, T):
        noise[i] = 0.9 * noise[i - 1] + eps[i]
    level = np.cumsum(rng.normal(0, 0.1, (T, D)), 0)          # 缓慢游走的整体水平，模拟真实数据的不平稳
    clean = cyc + noise + level
    x = clean.copy()
    if kind == "outlier":
        hit = rng.random((T, D)) < strength
        x[hit] += (rng.choice([-1, 1], (T, D)) * rng.uniform(4, 8, (T, D)))[hit]
    tr = x[:borders[0][1]]
    to = lambda a: torch.from_numpy((a - tr.mean(0)) / tr.std(0)).float()
    return to(x), to(clean), borders


def work(args):
    kind, strength, seed = args
    torch.set_num_threads(1)
    x, clean, borders = make(*args)
    kw = dict(L=L, H=H, seed=seed, data=(x, borders))
    linear, cyc = train("synthetic", None, **kw), train("synthetic", W, **kw)
    res = {k: {a: float(b) for a, b in v.items()} for k, v in compare(cyc, x, borders, clean).items()}
    se = n = 0
    with torch.no_grad():
        for (bx, _, p), (_, cy, _) in zip(Windows(x, borders[2], L, H, None, 256, False),
                                          Windows(clean, borders[2], L, H, None, 256, False)):
            e = (linear(bx, p) - cy).double()
            se, n = se + (e ** 2).sum().item(), n + e.numel()
    res["线性模型"] = dict(mse=se / n)
    print(kind, strength, seed, {k: round(v["mse"], 4) for k, v in res.items()}, flush=True)
    return dict(kind=kind, strength=strength, seed=seed, results=res)


if __name__ == "__main__":
    jobs = [(k, s, seed) for k, s in SETTINGS for seed in (2024, 2025, 2026)]
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    (OUT / "synthetic.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("ALL DONE")
