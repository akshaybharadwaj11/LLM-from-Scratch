#!/usr/bin/env python3
"""Build a comparison table for the parallelism experiments.

For every *completed* job in the experiment, downloads its logs (not the
checkpoints), parses Megatron's log lines, and writes results.csv plus a
markdown table to the terminal.

Usage (from the azureml-dist-train folder, with az defaults configured):
    python compare_runs.py
    python compare_runs.py --experiment parallelism-ablations --gbs 128 --seq 512
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import subprocess

HEADER = re.compile(
    r"=== nodes=(\d+) node_rank=\d+ TP=(\d+) PP=(\d+) EP=(\d+)"
    r"(?: precision=(\w+))? iters=(\d+) ==="
)
ITER = re.compile(
    r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\):\s*([\d.]+)"
    r"(?:.*?throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+))?"
    r"(?:.*?lm loss:\s*([\d.]+E[+-]\d+))?"
)
MEM = re.compile(r"max allocated:\s*([\d.]+)")
VAL = re.compile(r"validation loss at iteration\s+(\d+).*?lm loss value:\s*([\d.]+E[+-]\d+)")


def az_json(*args):
    out = subprocess.run(["az", "ml", *args, "-o", "json"],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out) if out.strip() else []


def latest_attempt_logs(dest):
    """Logs of the final attempt: user_logs/retry_NNN/ if the job was retried, else user_logs/."""
    logs = glob.glob(f"{dest}/**/user_logs/**/std_log*.txt", recursive=True)
    by_dir = {}
    for p in logs:
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    if not by_dir:
        return [], 0

    def attempt(d):
        m = re.search(r"retry_(\d+)$", d)
        return int(m.group(1)) if m else 0

    last = max(by_dir, key=attempt)
    return sorted(by_dir[last]), attempt(last)


def parse(log_text, gbs, seq, gpus_per_node):
    h = HEADER.search(log_text)
    if not h:
        return None
    nodes, tp, pp, ep, prec, iters = h.groups()
    nodes, tp, pp, ep = int(nodes), int(tp), int(pp), int(ep)
    world = nodes * gpus_per_node

    its = [(int(i), float(ms), float(tf) if tf else None, float(loss) if loss else None)
           for i, ms, tf, loss in ITER.findall(log_text)]
    steady = its[2:] if len(its) > 4 else its      # skip warm-up log intervals
    iter_ms = statistics.median(ms for _, ms, _, _ in steady) if steady else None
    tflops = [tf for *_, tf, _ in steady if tf is not None]
    mem = [float(m) for m in MEM.findall(log_text)]
    vals = VAL.findall(log_text)

    return {
        "nodes": nodes, "gpus": world, "TP": tp, "PP": pp, "EP": ep,
        "DP": world // (tp * pp), "precision": prec or "fp16", "iters": int(iters),
        "iter_ms": round(iter_ms, 1) if iter_ms else None,
        "tokens_per_s": round(gbs * seq / (iter_ms / 1000)) if iter_ms else None,
        "tflops_per_gpu": round(statistics.median(tflops), 2) if tflops else None,
        "peak_mem_mb": round(max(mem)) if mem else None,
        "final_train_loss": next((l for *_, l in reversed(its) if l is not None), None),
        "val_loss": float(vals[-1][1]) if vals else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="parallelism-ablations")
    ap.add_argument("--gbs", type=int, default=128, help="global batch size")
    ap.add_argument("--seq", type=int, default=512, help="sequence length")
    ap.add_argument("--gpus-per-node", type=int, default=4)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    jobs = [j for j in az_json("job", "list", "--max-results", "200")
            if j.get("experiment_name") == args.experiment and j.get("status") == "Completed"]
    print(f"{len(jobs)} completed jobs in '{args.experiment}'")

    rows = []
    for job in jobs:
        name, label = job["name"], job.get("display_name") or job["name"]
        dest = os.path.join(args.runs_dir, label)
        if not glob.glob(f"{dest}/**/std_log*.txt", recursive=True):
            print(f"downloading logs for {label} ({name}) ...")
            # no --output-name: downloads the default artifacts (logs), not checkpoints
            subprocess.run(["az", "ml", "job", "download", "-n", name,
                            "--download-path", dest], check=True,
                           stdout=subprocess.DEVNULL)
        logs, retries = latest_attempt_logs(dest)
        if retries:
            print(f"  {label}: preempted and retried; using logs from retry {retries}")
        text = "\n".join(open(p, errors="ignore").read() for p in logs)
        row = parse(text, args.gbs, args.seq, args.gpus_per_node)
        if row:
            rows.append({"run": label, **row, "retries": retries})
        else:
            print(f"  skipped {label}: no training header found (not a train.sh job?)")

    if not rows:
        print("nothing to compare")
        return
    rows.sort(key=lambda r: (r["precision"], r["run"]))
    cols = list(rows[0].keys())
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |")
    print("\nwritten: results.csv")


if __name__ == "__main__":
    main()