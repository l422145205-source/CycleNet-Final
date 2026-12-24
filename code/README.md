# CycleNet 复现与改进：代码说明

| 文件 | 作用 |
| --- | --- |
| `CycleNet_official/` | 原作者代码（Apache 2.0），改动见 `PATCHES.md` |
| `run_experiments.py`、`compare_with_paper.py`、`verify_checkpoint.py` | 第 2 步：运行官方代码、核对结果、独立重算 |
| `fast_cyclenet.py`、`test_equivalence.py` | 加速版实现，以及与官方结果的一致性测试 |
| `run_step3.py` | 第 3 步：复现实验 |
| `online_cycle.py`、`run_step4.py` | 第 4 步：在线周期校准（改进算法） |
| `online_cycle_v1_pointwise.py` | 改进算法的第一版，仅作过程记录 |
| `compare_versions.py` | 比较改进算法的第一版和最终版 |
| `test_causality.py` | 检查在线校准没有使用未来数据 |
| `synthetic_experiment.py` | 第 5 步：自己的合成实验 |
| `make_figures.py`、`build_report.py` | 由结果文件生成图片、表格和报告 |

## 准备

Python 3.13，执行 `pip install -r requirements.txt`。

- ETT：从 https://github.com/zhouhaoyi/ETDataset 下载 ETT-small 的 4 个 CSV，放入 `CycleNet_official/dataset/`。附件中已包含。
- Electricity：从 https://github.com/laiguokun/multivariate-time-series-data 下载 `electricity.txt.gz`，解压为 `data/electricity.txt`。文件较大，附件中没有包含。

ETT 数据的校验值见 `dataset_sha256.txt`。

## 运行

    python test_equivalence.py ETTh1 linear 96     # 与官方结果核对
    python run_step3.py ett 3                      # 3 个进程
    python run_step3.py electricity 1
    python run_step4.py 2
    python synthetic_experiment.py 3
    python make_figures.py
    python build_report.py                         # 需要 pandoc

已有结果的运行会自动跳过；要重新训练，请先移走 `results/` 中的对应文件。
