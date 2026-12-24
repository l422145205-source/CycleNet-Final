"""在线周期校准（本作业提出的改进），只用于线性版 CycleNet。

m[p]  <- m[p] + alpha * clip(z_s - m[p], -kappa, kappa)      每观测到一个值更新一次
Q'[p]  = Q[p] + gamma * (m[p] - m0[p])                        只修正训练之后发生的变化

z_s 是用截至 s 的滑动窗口归一化后的观测值，m0 是训练集上 z 在时刻 p 的平均值。
预测第 t 步及以后时，只使用 t 之前的观测。
线性模型的预测对 gamma 是线性的，因此误差是 gamma 的二次函数，一次遍历即可评估所有 gamma。
"""
import math

import numpy as np
import torch

ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.4)
KAPPAS = (0.5, 1.0, math.inf)
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RECENT = (1, 2, 4, 8)


def causal_normalize(x, L, W):
    """z_s = (x_s - 滑动均值) / 滑动标准差，窗口为不短于 L 的整数个周期。"""
    n = math.ceil(L / W) * W
    w = x.unfold(0, n, 1)                                   # (T-n+1, D, n)
    z = torch.zeros_like(x)
    z[n - 1:] = (x[n - 1:] - w.mean(-1)) / torch.sqrt(w.var(-1) + 1e-5)
    return z, n


def drift_table(z, n, train_end, W, alpha, kappa):
    """返回 drift[s] = 观测完 s 之后 m[s%W] - m0[s%W]；训练段内恒为 0。"""
    phases = torch.arange(n - 1, train_end) % W
    m0 = torch.stack([z[n - 1:train_end][phases == p].mean(0) for p in range(W)])
    m, drift = m0.clone(), torch.zeros_like(z)
    for s in range(train_end, len(z)):
        p = s % W
        m[p] += alpha * (z[s] - m[p]).clamp(-kappa, kappa)
        drift[s] = m[p] - m0[p]
    return drift


@torch.no_grad()
def gamma_errors(model, x, border, drift, batch=256):
    """返回各 gamma 的 (MSE, MAE)。drift=None 时为原始 CycleNet。"""
    L, H, W = model.L, model.H, model.W
    A = model.net.weight
    origins = torch.arange(border[0], border[1] - H + 1)
    span = torch.arange(-L, H)
    se, ae, n = torch.zeros(len(GAMMAS)).double(), torch.zeros(len(GAMMAS)).double(), 0
    for t in origins.split(batch):
        pos = t[:, None] + span
        w = x[pos]
        e = model(w[:, :L], t % W) - w[:, L:]
        # 与 pos 同一时刻、且早于 t 的最近一次观测
        # 模型查表时把输入起点当作 t，但漂移表按真实时刻索引，因此这里直接用真实时刻
        last = t[:, None] - 1 - (t[:, None] - 1 - pos) % W
        d = drift[last]
        std = torch.sqrt(w[:, :L].var(1, keepdim=True) + 1e-5)
        corr = (d[:, L:] - torch.einsum("hl,bld->bhd", A, d[:, :L])) * std
        for i, g in enumerate(GAMMAS):
            r = e + g * corr
            se[i] += (r ** 2).sum().double()
            ae[i] += r.abs().sum().double()
        n += e.numel()
    return (se / n).numpy(), (ae / n).numpy()


@torch.no_grad()
def recent_mean_errors(x, border, H, W, k, batch=256):
    """简单基线：用最近 k 个周期同一时刻的平均值预测。"""
    se = ae = n = 0
    for t in torch.arange(border[0], border[1] - H + 1).split(batch):
        pos = t[:, None] + torch.arange(H)
        last = t[:, None] - 1 - (t[:, None] - 1 - pos) % W
        pred = torch.stack([x[last - j * W] for j in range(k)]).mean(0)
        e = pred - x[pos]
        se, ae, n = se + (e ** 2).sum().item(), ae + e.abs().sum().item(), n + e.numel()
    return se / n, ae / n


def compare(model, x, borders):
    """在验证集上选参数，在测试集上比较原始 CycleNet、改进版、两种消融和简单基线。"""
    (_, train_end), va, te = borders
    z, n = causal_normalize(x, model.L, model.W)
    grid = {}
    for a in ALPHAS:
        for k in KAPPAS:
            d = drift_table(z, n, train_end, model.W, a, k)
            grid[a, k] = (gamma_errors(model, x, va, d)[0], gamma_errors(model, x, te, d))

    def pick(kappas=KAPPAS, gammas=range(len(GAMMAS))):
        a, k, g = min(((a, k, g) for a in ALPHAS for k in kappas for g in gammas),
                      key=lambda c: (grid[c[:2]][0][c[2]], c[2]))
        mse, mae = grid[a, k][1]
        return dict(mse=mse[g], mae=mae[g], val=grid[a, k][0][g], alpha=a, kappa=k, gamma=GAMMAS[g])

    first = grid[ALPHAS[0], KAPPAS[0]]
    best_k = min(RECENT, key=lambda k: recent_mean_errors(x, va, model.H, model.W, k)[0])
    rm = recent_mean_errors(x, te, model.H, model.W, best_k)
    return {"CycleNet": dict(mse=first[1][0][0], mae=first[1][1][0], val=first[0][0]),
            "改进版": pick(),
            "去掉截断": pick(kappas=(math.inf,)),
            "固定 gamma=1": pick(gammas=(len(GAMMAS) - 1,)),
            "近期周期平均": dict(mse=rm[0], mae=rm[1], alpha=best_k)}
