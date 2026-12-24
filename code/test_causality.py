"""检查在线校准没有使用未来数据：把 t 及以后的输入全部改成随机数，对 t 起的预测误差应完全不变。

真值单独通过 target 传入，不受改动影响。用法：python test_causality.py
"""
import torch

from fast_cyclenet import CYCLE, CycleNet, load_data
from online_cycle import cycle_shapes, drift_table, gamma_errors
from run_step4 import RUNS

for name in ("ETTh1", "ETTm1"):
    W, H = CYCLE[name], 96
    x, borders = load_data(name)
    model = CycleNet(96, H, x.shape[1], W)
    model.load_state_dict(torch.load(RUNS / f"{name}_linear_L96_H{H}_W{W}_seed2024.pth"))
    train_end, (start, end) = borders[0][1], borders[2]

    def errors(data, t):
        drift = drift_table(cycle_shapes(data, W), train_end, W, 0.2, 1.0)
        return gamma_errors(model, data, (t, t + H), drift, target=x)

    gen = torch.Generator().manual_seed(0)
    # 起点覆盖周期边界及其前后，以及周期中间
    base = (start // W + 5) * W
    for t in (base - 1, base, base + 1, base + W // 2, end - H):
        changed = x.clone()
        changed[t:] = torch.randn(changed[t:].shape, generator=gen) * 10
        a, b = errors(x, t), errors(changed, t)
        assert (a[0] == b[0]).all() and (a[1] == b[1]).all(), (name, t)
        assert a[0][0] != a[0][-1], "修正量不应为 0"
        # 反向检查：改动 t 之前的数据，误差应当变化
        changed = x.clone()
        changed[t - W:t] += torch.randn(W, x.shape[1], generator=gen)
        assert (errors(changed, t)[0] != a[0]).any()
    print(name, "通过：5 个预测起点都没有使用未来数据")
