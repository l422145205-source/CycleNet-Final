"""批量运行官方 CycleNet 代码，并保存每次运行的命令、日志和指标。

示例：python run_experiments.py --datasets ETTh1 --horizons 96 192 336 720 --out ../results/step2
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parent / "CycleNet_official"
# 与官方 scripts/CycleNet/Linear-Input-96、MLP-Input-96 保持一致
CYCLE = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 96, "ETTm2": 96}


def official_lr(dataset, model_type):
    folder = "Linear" if model_type == "linear" else "MLP"
    text = (CODE / f"scripts/CycleNet/{folder}-Input-96/{dataset.lower()}.sh").read_text()
    lr = re.search(r"--learning_rate (\S+)", text).group(1)
    batch = re.search(r"--batch_size (\d+)", text).group(1)
    assert int(re.search(r"--cycle (\d+)", text).group(1)) == CYCLE[dataset]
    return lr, batch


def run_one(job, out):
    dataset, model_type, horizon, seed = job
    name = f"{dataset}_{model_type}_L96_H{horizon}_seed{seed}"
    work = out / "runs" / name
    metrics = work / "metrics.json"
    if metrics.exists():
        return json.loads(metrics.read_text())
    work.mkdir(parents=True, exist_ok=True)
    lr, batch = official_lr(dataset, model_type)
    cmd = [sys.executable, "-u", str(CODE / "run.py"), "--is_training", "1",
           "--root_path", str(CODE / "dataset") + "/", "--data_path", f"{dataset}.csv",
           "--model_id", f"{dataset}_96_{horizon}", "--model", "CycleNet", "--data", dataset,
           "--features", "M", "--seq_len", "96", "--pred_len", str(horizon), "--enc_in", "7",
           "--cycle", str(CYCLE[dataset]), "--model_type", model_type, "--train_epochs", "30",
           "--patience", "5", "--itr", "1", "--batch_size", batch, "--learning_rate", lr,
           "--random_seed", str(seed), "--num_workers", "0"]
    start = time.time()
    with open(work / "train.log", "w") as log:
        subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"})
    text = (work / "train.log").read_text()
    mse, mae = map(float, re.findall(r"^mse:([\d.eE+-]+), mae:([\d.eE+-]+)", text, re.M)[-1])
    row = dict(dataset=dataset, model=model_type, horizon=horizon, seed=seed, mse=mse, mae=mae,
               epochs=len(re.findall(r"^Epoch: \d+, Steps", text, re.M)),
               seconds=round(time.time() - start, 1), command=" ".join(cmd))
    metrics.write_text(json.dumps(row, ensure_ascii=False, indent=1))
    print(f"{name}: mse={mse:.4f} mae={mae:.4f} epochs={row['epochs']} {row['seconds']}s", flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["ETTh1"], choices=list(CYCLE))
    p.add_argument("--models", nargs="+", default=["linear"], choices=["linear", "mlp"])
    p.add_argument("--horizons", nargs="+", type=int, default=[96])
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026, 2027, 2028])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    jobs = [(d, m, h, s) for d in a.datasets for m in a.models for h in a.horizons for s in a.seeds]
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda j: run_one(j, out), jobs))
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
