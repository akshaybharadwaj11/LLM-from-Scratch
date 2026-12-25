"""Prompts for DPO preference data, from TinyStoriesInstruct's TRAIN file.

Every prompt requires 2+ words (the DPO target), phrased with the v3 templates
(already guarded against the eval's held-out phrasings). The eval set comes from
the validation file, so these prompts never overlap with it.
"""
import argparse
import json
import random

from huggingface_hub import HfApi, hf_hub_download
from sft_prep import REPO, build_instruction_v3, parse_entry, pick_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    path = hf_hub_download(REPO, pick_file(files, "train"), repo_type="dataset", local_dir="/tmp/tsi")
    with open(path, encoding="utf-8", errors="ignore") as f:
        entries = f.read().split("<|endoftext|>")

    rng = random.Random(args.seed)
    rng.shuffle(entries)
    items = []
    for e in entries:
        parsed = parse_entry(e)
        if not parsed:
            continue
        meta, _, _ = parsed
        words = [w.strip() for w in meta.get("words", "").split(",") if w.strip()]
        if len(words) < 2:
            continue
        feats = [f.strip().lower() for f in meta.get("features", "").split(",")]
        items.append({
            "id": len(items),
            "instruction": build_instruction_v3(meta, rng, force_words=True),
            "words": words,
            "wants_dialogue": "dialogue" in feats,
        })
        if len(items) >= args.n:
            break

    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"DPO prompts: {len(items)} -> {args.out}")
    for it in items[:3]:
        print("  ", it["instruction"])


if __name__ == "__main__":
    main()
