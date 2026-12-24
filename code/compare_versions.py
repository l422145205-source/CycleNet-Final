"""比较改进算法的第一版（逐点更新）和最终版（按完整周期更新），H=96，种子 2024。"""
import torch

import online_cycle as final
import online_cycle_v1_pointwise as first
from fast_cyclenet import CYCLE, CycleNet, load_data
from run_step4 import RUNS

for name in ("ETTh1", "ETTm1"):
    x, borders = load_data(name)
    model = CycleNet(96, 96, x.shape[1], CYCLE[name])
    model.load_state_dict(torch.load(RUNS / f"{name}_linear_L96_H96_W{CYCLE[name]}_seed2024.pth"))
    for label, module in (("第一版", first), ("最终版", final)):
        r = module.compare(model, x, borders)
        for k in ("CycleNet", "改进版"):
            print(f"{name} {label} {k}: 验证 {r[k]['val']:.4f}  测试 {r[k]['mse']:.4f}")
