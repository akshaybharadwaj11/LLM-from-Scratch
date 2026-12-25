#!/usr/bin/env python3
"""Collect metrics.json from every completed job in the 'evaluation' experiment and
print one comparison table (also written to eval_results.csv).

Usage (from the azureml-dist-train folder, with az defaults configured):
    python eval_report.py
"""
import argparse
import csv
import glob
import json
import os
import subprocess

MODEL_ORDER = {"base": 0, "sft-v1": 1, "sft-v2": 2, "sft-v3": 3, "dpo-v3": 4}


def az_json(*args):
    out = subprocess.run(["az", "ml", *args, "-o", "json"],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out) if out.strip() else []


def pct(x):
    return "" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="evaluation")
    ap.add_argument("--dir", default="evals")
    args = ap.parse_args()

    jobs = [j for j in az_json("job", "list", "--max-results", "200")
            if j.get("experiment_name") == args.experiment and j.get("status") == "Completed"]
    print(f"{len(jobs)} completed eval jobs")

    results = []
    for job in jobs:
        label = job.get("display_name") or job["name"]
        dest = os.path.join(args.dir, label)
        if not glob.glob(f"{dest}/**/metrics.json", recursive=True):
            print(f"downloading {label} ...")
            subprocess.run(["az", "ml", "job", "download", "-n", job["name"], "--output-name", "out",
                            "--download-path", dest], check=True, stdout=subprocess.DEVNULL)
        found = glob.glob(f"{dest}/**/metrics.json", recursive=True)
        if not found:
            print(f"  skipped {label}: no metrics.json")
            continue
        with open(found[0]) as f:
            results.append(json.load(f))

    rows = []
    for m in sorted(results, key=lambda m: MODEL_ORDER.get(m["model"], 99)):
        for mode in ("greedy", "sampled"):
            s = m["scores"]
            al, tp, pp = s.get(f"{mode}/all", {}), s.get(f"{mode}/template", {}), s.get(f"{mode}/paraphrase", {})
            rows.append({
                "model": m["model"], "decoding": mode,
                "all words (template)": pct(tp.get("all_words")),
                "all words (paraphrase)": pct(pp.get("all_words")),
                "word recall": pct(al.get("word_recall")),
                "dialogue when asked": pct(al.get("dialogue")),
                "clean end": pct(al.get("clean_end")),
                "metadata leak": pct(al.get("leak")),
                "repeated sentence": pct(al.get("repeat")),
                "mean words": f"{al.get('words', 0):.0f}",
                "response loss": f"{m['response_loss']:.3f}",
            })
    if not rows:
        print("nothing to report")
        return

    cols = list(rows[0].keys())
    with open("eval_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(r[c] for c in cols) + " |")
    n = results[0]["n_prompts"]
    print(f"\n{n} prompts per model; response loss = reference stories under the instruction "
          f"template (same for both decodings). written: eval_results.csv")


if __name__ == "__main__":
    main()
