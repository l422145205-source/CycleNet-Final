# CycleNet 论文复现与改进：让周期表在预测阶段继续更新

机器学习课程期末实验。在 CycleNet 复现的基础上，研究输入窗口长度对周期表作用的影响，并在预测阶段用已观测的数据更新周期表。

- [实验说明与运行命令](code/README.md)
- [在线周期校准实现](code/online_cycle.py) 和 [因果性检查](code/test_causality.py)
- [复现实验](code/run_step3.py)、[在线校准实验](code/run_step4.py) 和 [合成实验](code/synthetic_experiment.py)
- [原版 CycleNet](code/CycleNet_official/) 与 [改动说明](code/PATCHES.md)

## 快速开始

使用 Python 3.13，在仓库根目录运行以下命令，核对加速实现与原版在 ETTh1 上的结果。

~~~bash
cd code
python -m pip install -r requirements.txt
python test_equivalence.py ETTh1 linear 96
~~~

四个 ETT 数据文件已包含在仓库中。Electricity 数据需按实验说明另行下载。训练输出写入仓库根目录下的 results 文件夹。
