"""加速实现与官方逐次结果（result.txt）对比。"""
import re
import sys

import torch

from fast_cyclenet import CYCLE, HERE, train

torch.set_num_threads(1)
name, kind, H = sys.argv[1], sys.argv[2], int(sys.argv[3])
text = (HERE / "CycleNet_official/result.txt").read_text()
ref = float(re.search(rf"^{name}_96_{H}_.*sl96_pl{H}_.*_{kind}_seed2024\s*\nmse:([\d.]+)", text, re.M).group(1))
row = train(name, CYCLE[name], kind, H=H)
print(f"  官方 {ref:.6f}  加速版 {row['mse']:.6f}  差 {abs(ref - row['mse']):.1e}")
assert abs(ref - row["mse"]) < 1e-4
