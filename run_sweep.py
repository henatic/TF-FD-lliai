import csv
import os
import re
import subprocess
import sys
import time

RESULTS_CSV = "results/sweep_results.csv"
SAVE_ROOT = "./results/ablation_sweep"

MODELS = [
    "vgg19",
    "vgg11",
    "resnet18",
    "mobilenet_v3_small",
    "shufflenet_v2_x1_0",
]

# Shared baseline config
BASELINE = {
    "epochs": 10,
    "batch_size": 128,
    "lr": 0.01,
    "input_size": 32,
    "normalization": "imagenet",
    "num_tuples": 3,
    "lambda_inter": 0.0005,
    "lambda_intra": 0.0008,
    "kd_warm_up": 5.0,
    "seed": 2,
}

# One-factor-at-a-time variations relative to BASELINE
EXPERIMENTS = [
    ("baseline", {}),
    ("ce_only", {"lambda_inter": 0.0, "lambda_intra": 0.0}),
    ("tfd_strong", {"lambda_inter": 0.005, "lambda_intra": 0.0004}),
    ("tuples_2", {"num_tuples": 2}),
    ("tuples_4", {"num_tuples": 4}),
    ("input_224", {"input_size": 224}),
    ("bs_64", {"batch_size": 64}),
    ("bs_256", {"batch_size": 256}),
    ("lr_0.005", {"lr": 0.005}),
    ("lr_0.05", {"lr": 0.05}),
    ("warmup_20", {"kd_warm_up": 20.0}),
]

CSV_FIELDS = [
    "model", "exp_name", "status", "param_mb",
    "epochs", "batch_size", "lr", "input_size", "num_tuples",
    "lambda_inter", "lambda_intra", "kd_warm_up",
    "best_top1", "best_top5", "final_top1",
    "avg_epoch_sec", "total_sec", "log_path",
]


def parse_log(log_path):
    """Extracts parameter size, accuracy metrics, and timings from train_kd.py log.txt."""
    if not os.path.exists(log_path):
        return {}

    with open(log_path, "r") as f:
        text = f.read()

    param_match = re.search(r"Student param size = ([\d.]+)MB", text)
    prec_matches = re.findall(r"Prec@1:\s*([\d.]+),\s*Prec@5:\s*([\d.]+)", text)
    epoch_times = [int(t) for t in re.findall(r"Epoch time:\s*(\d+)s", text)]
    overall_match = re.search(r"Overall training time:\s*(\d+)h\s*(\d+)m\s*([\d.]+)s", text)

    top1_list = [float(p[0]) for p in prec_matches]
    top5_list = [float(p[1]) for p in prec_matches]

    total_sec = None
    if overall_match:
        h, m, s = int(overall_match.group(1)), int(overall_match.group(2)), float(overall_match.group(3))
        total_sec = round(h * 3600 + m * 60 + s, 2)

    return {
        "param_mb": round(float(param_match.group(1)), 3) if param_match else None,
        "best_top1": max(top1_list) if top1_list else None,
        "best_top5": max(top5_list) if top5_list else None,
        "final_top1": top1_list[-1] if top1_list else None,
        "avg_epoch_sec": round(sum(epoch_times) / len(epoch_times), 2) if epoch_times else None,
        "total_sec": total_sec,
    }


def main():
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    file_exists = os.path.exists(RESULTS_CSV)

    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()

        for model in MODELS:
            for exp_name, overrides in EXPERIMENTS:
                cfg = {**BASELINE, **overrides}
                note = f"{model}_{exp_name}"
                log_path = os.path.join(SAVE_ROOT, note, "log.txt")

                cmd = [
                    sys.executable, "-u", "train_kd.py",
                    "--save_root", SAVE_ROOT,
                    "--hub_repo", "torchvision",
                    "--s_name", model,
                    "--kd_mode", "tfd",
                    "--epochs", str(cfg["epochs"]),
                    "--batch_size", str(cfg["batch_size"]),
                    "--lr", str(cfg["lr"]),
                    "--input_size", str(cfg["input_size"]),
                    "--normalization", cfg["normalization"],
                    "--num_tuples", str(cfg["num_tuples"]),
                    "--lambda_inter", str(cfg["lambda_inter"]),
                    "--lambda_intra", str(cfg["lambda_intra"]),
                    "--kd-warm-up", str(cfg["kd_warm_up"]),
                    "--seed", str(cfg["seed"]),
                    "--note", note,
                ]

                print(f"\n>>> Running {note} ...")
                t0 = time.time()
                proc = subprocess.run(cmd)
                wall_sec = round(time.time() - t0, 2)

                parsed = parse_log(log_path)
                row = {
                    "model": model,
                    "exp_name": exp_name,
                    "status": "ok" if proc.returncode == 0 else f"fail({proc.returncode})",
                    "param_mb": parsed.get("param_mb"),
                    "epochs": cfg["epochs"],
                    "batch_size": cfg["batch_size"],
                    "lr": cfg["lr"],
                    "input_size": cfg["input_size"],
                    "num_tuples": cfg["num_tuples"],
                    "lambda_inter": cfg["lambda_inter"],
                    "lambda_intra": cfg["lambda_intra"],
                    "kd_warm_up": cfg["kd_warm_up"],
                    "best_top1": parsed.get("best_top1"),
                    "best_top5": parsed.get("best_top5"),
                    "final_top1": parsed.get("final_top1"),
                    "avg_epoch_sec": parsed.get("avg_epoch_sec"),
                    "total_sec": parsed.get("total_sec") or wall_sec,
                    "log_path": log_path,
                }
                writer.writerow(row)
                f.flush()
                print(
                    f"<<< Done {note}: status={row['status']} | "
                    f"best_top1={row['best_top1']} | total_sec={row['total_sec']}s"
                )


if __name__ == "__main__":
    main()