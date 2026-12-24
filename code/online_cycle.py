"""在线周期校准（本作业提出的改进），只用于线性版 CycleNet。

每观测完一个完整周期 k，先用该周期自身的均值和标准差归一化得到形状 z_k，再更新：
m      <- m + alpha * clip(z_k - m, -kappa, kappa)
Q'     =  Q + gamma * (m - m0)                    只修正训练之后发生的变化

m0 是训练集各周期 z_k 的平均值。预测第 t 步及以后时，只使用 t 之前已经结束的周期。
线性模型的预测对 gamma 是线性的，因此一次遍历即可评估所有 gamma。

第一版（online_cycle_v1_pointwise.py）逐点更新并用滑动窗口归一化，会把整体水平的波动
也当成周期变化；这一版每个周期减去自身均值，只保留形状。
"""
import math

import numpy as np
import torch

ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.4)
KAPPAS = (0.5, 1.0, math.inf)
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RECENT = (1, 2, 4, 8)


def cycle_shapes(x, W):
    """把序列切成完整周期，并各自归一化，返回 (周期数, W, D)。"""
    K = len(x) // W
    b = x[:K * W].view(K, W, -1)
    return (b - b.mean(1, keepdim=True)) / torch.sqrt(b.var(1, keepdim=True) + 1e-5)


def drift_table(z, train_end, W, alpha, kappa):
    """drift[k] 是前 k 个周期都已观测完时的 m - m0；训练段内恒为 0。"""
    K0 = train_end // W
    m0 = z[:K0].mean(0)
    m, drift = m0.clone(), [torch.zeros_like(m0)] * (K0 + 1)
    for k in range(K0, len(z)):
        m = m + alpha * (z[k] - m).clamp(-kappa, kappa)
        drift.append(m - m0)
    return torch.stack(drift)


@torch.no_grad()
def gamma_errors(model, x, border, drift, target=None, batch=256):
    """返回各 gamma 的 (MSE, MAE)，gamma=0 即原始 CycleNet。target 为计算误差所用的序列，默认就是 x。"""
    target = x if target is None else target
    L, H, W = model.L, model.H, model.W
    A = model.net.weight
    origins = torch.arange(border[0], border[1] - H + 1)
    span = torch.arange(-L, H)
    se, ae, n = torch.zeros(len(GAMMAS)).double(), torch.zeros(len(GAMMAS)).double(), 0
    for t in origins.split(batch):
        pos = t[:, None] + span
        w = x[pos]
        e = model(w[:, :L], t % W) - target[pos[:, L:]]
        # t // W 是 t 之前已完整结束的周期数；漂移表按真实时刻索引
        d = drift[(t // W)[:, None], pos % W]
        std = torch.sqrt(w[:, :L].var(1, keepdim=True) + 1e-5)
        corr = (d[:, L:] - torch.einsum("hl,bld->bhd", A, d[:, :L])) * std
        for i, g in enumerate(GAMMAS):
            r = e + g * corr
            se[i] += (r ** 2).sum().double()
            ae[i] += r.abs().sum().double()
        n += e.numel()
    return (se / n).numpy(), (ae / n).numpy()


@torch.no_grad()
def recent_mean_errors(x, border, H, W, k, target=None, batch=256):
    """简单基线：用最近 k 个周期同一时刻的平均值预测。"""
    target = x if target is None else target
    se = ae = n = 0
    for t in torch.arange(border[0], border[1] - H + 1).split(batch):
        pos = t[:, None] + torch.arange(H)
        last = t[:, None] - 1 - (t[:, None] - 1 - pos) % W
        pred = torch.stack([x[last - j * W] for j in range(k)]).mean(0)
        e = pred - target[pos]
        se, ae, n = se + (e ** 2).sum().item(), ae + e.abs().sum().item(), n + e.numel()
    return se / n, ae / n


def compare(model, x, borders, target=None):
    """在验证集上选参数，在测试集上比较原始 CycleNet、改进版、两种消融和简单基线。

    target 只用于测试误差（合成实验中传入不含异常值的序列）。
    """
    (_, train_end), va, te = borders
    z = cycle_shapes(x, model.W)
    grid = {}
    for a in ALPHAS:
        for k in KAPPAS:
            d = drift_table(z, train_end, model.W, a, k)
            grid[a, k] = (gamma_errors(model, x, va, d)[0], gamma_errors(model, x, te, d, target))

    def pick(kappas=KAPPAS, gammas=range(len(GAMMAS))):
        a, k, g = min(((a, k, g) for a in ALPHAS for k in kappas for g in gammas),
                      key=lambda c: (grid[c[:2]][0][c[2]], c[2]))
        mse, mae = grid[a, k][1]
        return dict(mse=mse[g], mae=mae[g], val=grid[a, k][0][g], alpha=a, kappa=k, gamma=GAMMAS[g])

    first = grid[ALPHAS[0], KAPPAS[0]]
    best_k = min(RECENT, key=lambda k: recent_mean_errors(x, va, model.H, model.W, k)[0])
    rm = recent_mean_errors(x, te, model.H, model.W, best_k, target)
    return {"CycleNet": dict(mse=first[1][0][0], mae=first[1][1][0], val=first[0][0]),
            "改进版": pick(),
            "去掉截断": pick(kappas=(math.inf,)),
            "固定 gamma=1": pick(gammas=(len(GAMMAS) - 1,)),
            "近期周期平均": dict(mse=rm[0], mae=rm[1], k=best_k)}
