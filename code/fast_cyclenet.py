"""CycleNet 的加速训练实现。

模型、优化器、学习率衰减、早停和随机数使用顺序都与官方代码一致，
只把逐样本的数据读取改成整批取窗口。test_equivalence.py 核对两者结果。
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
CYCLE = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96, "Electricity": 168}


def load_data(name):
    """返回标准化后的整段序列，以及训练/验证/测试的起止位置（不含输入窗口）。"""
    if name == "Electricity":
        x = np.loadtxt(HERE / "data/electricity.txt", delimiter=",")
        n = len(x)
        train, test = int(n * 0.7), int(n * 0.2)
        borders = [(0, train), (train, n - test), (n - test, n)]
    else:
        x = pd.read_csv(HERE / f"CycleNet_official/dataset/{name}.csv").iloc[:, 1:].to_numpy()
        month = 30 * 24 * (4 if name.startswith("ETTm") else 1)
        borders = [(0, 12 * month), (12 * month, 16 * month), (16 * month, 20 * month)]
    tr = x[:borders[0][1]]
    return torch.from_numpy((x - tr.mean(0)) / tr.std(0)).float(), borders


class CycleNet(nn.Module):
    """W=None 时去掉周期表，等价于官方的 RLinear / RMLP。"""

    def __init__(self, L, H, D, W, kind="linear", hidden=512):
        super().__init__()
        self.L, self.H, self.W = L, H, W
        if W is not None:
            self.Q = nn.Parameter(torch.zeros(W, D))
        self.net = nn.Linear(L, H) if kind == "linear" else nn.Sequential(
            nn.Linear(L, hidden), nn.ReLU(), nn.Linear(hidden, H))

    def forward(self, x, phase):
        mean = x.mean(1, keepdim=True)
        std = torch.sqrt(x.var(1, keepdim=True) + 1e-5)
        x = (x - mean) / std
        if self.W is not None:
            idx = phase.view(-1, 1) + torch.arange(self.L + self.H).view(1, -1)
            c = self.Q[idx % self.W]
            x = x - c[:, :self.L]
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        if self.W is not None:
            y = y + c[:, self.L:]
        return y * std + mean


class Windows:
    """与官方 Dataset 的取样范围相同：验证集、测试集的输入可以向前借 L 步。"""

    def __init__(self, x, border, L, H, W, batch, train):
        first = border[0] + (L if border[0] == 0 else 0)
        self.origins = torch.arange(first, border[1] - H + 1)     # 第一个预测步
        self.x, self.L, self.H, self.W = x, L, H, W or 1
        self.span = torch.arange(-L, H)
        self.loader = DataLoader(range(len(self.origins)), batch_size=batch, shuffle=train, drop_last=train)

    def __iter__(self):
        for i in self.loader:
            t = self.origins[i]
            w = self.x[t[:, None] + self.span]
            yield w[:, :self.L], w[:, self.L:], t % self.W


@torch.no_grad()
def batch_mean_mse(model, windows):
    return np.average([nn.functional.mse_loss(model(x, p), y).item() for x, y, p in windows])


@torch.no_grad()
def evaluate(model, windows):
    se = ae = n = 0
    for x, y, p in windows:
        e = (model(x, p) - y).double()
        se, ae, n = se + (e ** 2).sum().item(), ae + e.abs().sum().item(), n + e.numel()
    return se / n, ae / n


def train(name, W, kind="linear", L=96, H=96, seed=2024, lr=None, batch=None, out=None, epochs=30, patience=5,
          data=None):
    tag = f"{name}_{kind}_L{L}_H{H}_W{W}_seed{seed}"
    if out is not None and (Path(out) / f"{tag}.json").exists():
        return json.loads((Path(out) / f"{tag}.json").read_text())
    lr = lr or (0.005 if kind == "mlp" else 0.01)
    batch = batch or (64 if name == "Electricity" else 256)
    start = time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)
    x, borders = data or load_data(name)
    model = CycleNet(L, H, x.shape[1], W, kind)
    tr, va, te = (Windows(x, b, L, H, W, batch, train=i < 2) for i, b in enumerate(borders))
    # 官方代码创建了 OneCycleLR 却没有使用它调度，但创建时已把第一轮学习率设为 lr/25、beta1 设为 0.95
    opt = torch.optim.Adam(model.parameters(), lr=lr / 25, betas=(0.95, 0.999))
    best, bad, state, history = np.inf, 0, None, []
    for epoch in range(1, epochs + 1):
        losses = []
        for bx, by, p in tr:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(bx, p), by)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = batch_mean_mse(model, va)
        torch.empty((), dtype=torch.int64).random_()   # 官方每轮还会遍历一次测试集，消耗一个随机数
        history.append((epoch, float(np.mean(losses)), float(val)))
        if val <= best:
            best, bad, state = val, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        for g in opt.param_groups:
            g["lr"] = lr if epoch < 3 else lr * 0.8 ** (epoch - 3)
    model.load_state_dict(state)
    mse, mae = evaluate(model, te)
    row = dict(dataset=name, model=kind, L=L, horizon=H, W=W, seed=seed, mse=mse, mae=mae, val_mse=float(best),
               epochs=epoch, seconds=round(time.time() - start, 1), lr=lr, batch=batch)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(state, out / f"{tag}.pth")
        (out / f"{tag}.json").write_text(json.dumps({**row, "history": history}))
    if data is not None:
        return model
    print(f"{tag}: mse={mse:.4f} mae={mae:.4f} epochs={epoch} {row['seconds']}s", flush=True)
    return row
