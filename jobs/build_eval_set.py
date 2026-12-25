"""Build the evaluation prompt set from TinyStoriesInstruct's VALIDATION file (never trained on).

Each item asks for a story that uses 2+ required words taken from the entry's
"Words:" metadata; dialogue is requested when the entry's Features include
Dialogue, so the reference story matches the request. Half the prompts use the
exact phrasing of the SFT templates ("template"), half use phrasings SFT never
saw ("paraphrase"), which measures how far instruction-following generalizes.
Deterministic: the same seed always gives the same set, so every model is
scored on identical prompts.
"""
import argparse
import json
import random

from huggingface_hub import HfApi, hf_hub_download
from sft_prep import FEATURE_TEXT, PLAIN_TEMPLATES, REPO, parse_entry, pick_file

PARAPHRASES = [
    "Write a story for kids that includes the words {words}.",
    "Can you tell me a story using these words: {words}?",
    "Please write a short tale. It must contain the words {words}.",
]
PARAPHRASE_DIALOGUE = ["Have the characters talk to each other.", "Make the characters speak."]


def join_words(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def build(entries, n, seed):
    rng = random.Random(seed)
    candidates = []
    for e in entries:
        parsed = parse_entry(e)
        if not parsed:
            continue
        meta, story, _ = parsed
        words = [w.strip() for w in meta.get("words", "").split(",") if w.strip()]
        if len(words) < 2:
            continue
        feats = [f.strip().lower() for f in meta.get("features", "").split(",")]
        candidates.append((words, "dialogue" in feats, story))
    rng.shuffle(candidates)

    items = []
    for i, (words, wants_dialogue, story) in enumerate(candidates[:n]):
        if i % 2 == 0:
            subset = "template"
            instruction = f"{rng.choice(PLAIN_TEMPLATES)} Use the words {', '.join(words)}."
            if wants_dialogue:
                instruction += " " + FEATURE_TEXT["dialogue"]
        else:
            subset = "paraphrase"
            instruction = rng.choice(PARAPHRASES).format(words=join_words(words))
            if wants_dialogue:
                instruction += " " + rng.choice(PARAPHRASE_DIALOGUE)
        items.append({"id": i, "subset": subset, "instruction": instruction, "words": words,
                      "wants_dialogue": wants_dialogue, "reference": story})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    path = hf_hub_download(REPO, pick_file(files, "valid"), repo_type="dataset", local_dir="/tmp/tsi")
    with open(path, encoding="utf-8", errors="ignore") as f:
        entries = f.read().split("<|endoftext|>")
    items = build(entries, args.n, args.seed)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n_dlg = sum(it["wants_dialogue"] for it in items)
    print(f"eval set: {len(items)} prompts ({n_dlg} ask for dialogue) -> {args.out}")
    for it in items[:4]:
        print(f"  [{it['subset']}] {it['instruction']}")


if __name__ == "__main__":
    main()