"""不调用官方代码，按论文公式独立重算测试误差，核对 ETTh1 的已训练模型。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

run = Path(sys.argv[1])
data = Path(__file__).resolve().parent / "CycleNet_official/dataset/ETTh1.csv"
info = json.loads((run / "metrics.json").read_text())
H, L, W, month = info["horizon"], 96, 24, 30 * 24
sd = torch.load(next(run.glob("checkpoints/*/checkpoint.pth")), weights_only=True)
Q, A, b = (sd[k].double().numpy() for k in ("cycleQueue.data", "model.weight", "model.bias"))
x = pd.read_csv(data).iloc[:, 1:].to_numpy()
x = (x - x[:12 * month].mean(0)) / x[:12 * month].std(0)
se = ae = n = 0
for t in range(16 * month, 20 * month - H + 1):          # t 为第一个预测步
    w = x[t - L:t]
    mu, sigma = w.mean(0), np.sqrt(w.var(0, ddof=1) + 1e-5)
    c_in, c_out = Q[np.arange(t - L, t) % W], Q[np.arange(t, t + H) % W]
    pred = (A @ ((w - mu) / sigma - c_in) + b[:, None] + c_out) * sigma + mu
    e = pred - x[t:t + H]
    se, ae, n = se + (e ** 2).sum(), ae + np.abs(e).sum(), n + e.size
print(f"{run.name}: 独立重算 mse={se/n:.6f} mae={ae/n:.6f} | 官方代码 mse={info['mse']:.6f} mae={info['mae']:.6f}")
assert abs(se / n - info["mse"]) < 1e-5 and abs(ae / n - info["mae"]) < 1e-5
