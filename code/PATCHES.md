# 对官方代码的改动

来源：https://github.com/ACAT-SCUT/CycleNet ，提交 d807e51fc2dcd143885ee639d97965a7ab0926f4（Apache 2.0）

1. `utils/tools.py`：`np.Inf` 改为 `np.inf`。NumPy 2 已删除旧写法，数值含义不变。

运行参数的差别：`--num_workers 0`（官方默认 10），由 `run_experiments.py` 并行启动多个进程。
