"""Download TinyStories (V2, GPT-4 subset) and convert it to Megatron's .bin/.idx format.

Uses huggingface_hub to fetch the raw .txt files directly, so it doesn't need
`datasets`/pyarrow (which conflict with the NGC image's pinned NumPy 1.x).

Produces, in --out:
  tinystories_train_text_document.{bin,idx}
  tinystories_validation_text_document.{bin,idx}
Tokenizer: GPT-2 (HuggingFaceTokenizer, model "gpt2"); use the same in training.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True, help="job output folder (mounted blob)")
parser.add_argument("--workers", type=int, default=32)
args = parser.parse_args()

MEGATRON = os.environ.get("MEGATRON_HOME", "/opt/Megatron-LM")
LOCAL = "/tmp/tinystories"  # write locally first; copy to blob at the end
os.makedirs(LOCAL, exist_ok=True)
os.makedirs(args.out, exist_ok=True)

FILES = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "validation": "TinyStoriesV2-GPT4-valid.txt",
}

for split, filename in FILES.items():
    path = hf_hub_download(
        repo_id="roneneldan/TinyStories", filename=filename,
        repo_type="dataset", local_dir=LOCAL,
    )
    with open(path, encoding="utf-8", errors="ignore") as f:
        stories = f.read().split("<|endoftext|>")

    jsonl = f"{LOCAL}/{split}.jsonl"
    kept = 0
    with open(jsonl, "w") as f:
        for text in stories:
            text = text.strip()
            if text:
                f.write(json.dumps({"text": text}) + "\n")
                kept += 1
    print(f"[{split}] {kept:,} stories written to {jsonl}", flush=True)

    subprocess.run(
        [
            sys.executable, f"{MEGATRON}/tools/preprocess_data.py",
            "--input", jsonl,
            "--output-prefix", f"{LOCAL}/tinystories_{split}",
            "--tokenizer-type", "HuggingFaceTokenizer",
            "--tokenizer-model", "gpt2",
            "--append-eod",
            "--workers", str(args.workers),
        ],
        check=True,
    )

for name in sorted(os.listdir(LOCAL)):
    if name.endswith((".bin", ".idx")):
        shutil.copy(f"{LOCAL}/{name}", f"{args.out}/{name}")
        size_mb = os.path.getsize(f"{args.out}/{name}") / 1e6
        print(f"copied {name} ({size_mb:,.1f} MB)", flush=True)

print("PREPROCESSING DONE")