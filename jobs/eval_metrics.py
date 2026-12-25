"""Automatic checks for generated stories. Pure Python, no GPU or Megatron needed.

Per response:
  all_words    every required word appears (case-insensitive prefix match, so
               "jump" matches "jumped" but "sticky" does not match "stick")
  word_recall  fraction of required words that appear
  dialogue     a quoted span appears (scored only when the prompt asked for dialogue)
  clean_end    generation stopped with end-of-text before the token limit
  leak         a metadata line such as "Summary:" appears (the SFT v1 bug)
  repeat       some sentence of 4+ words appears twice (degenerate looping)
  words        response length in words
"""
import re
from collections import defaultdict

META_RE = re.compile(r"^\s*(summary|words|features|random sentence|story)\s*:", re.M | re.I)
QUOTE_RE = re.compile(r'["\u201c][^"\u201d]{2,}["\u201d]')


def has_word(text, word):
    return re.search(r"\b" + re.escape(word.lower()), text.lower()) is not None


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip().lower() for p in parts if len(p.split()) >= 4]


def has_repeat(text):
    s = sentences(text)
    return len(s) != len(set(s))


def score_response(text, ended_cleanly, words, wants_dialogue):
    hits = [has_word(text, w) for w in words]
    return {
        "all_words": all(hits),
        "word_recall": sum(hits) / len(hits),
        "dialogue": bool(QUOTE_RE.search(text)) if wants_dialogue else None,
        "clean_end": bool(ended_cleanly),
        "leak": bool(META_RE.search(text)),
        "repeat": has_repeat(text),
        "words": len(text.split()),
    }


def aggregate(records, modes=("greedy", "sampled")):
    """records: dicts with subset, words, wants_dialogue, and <mode>/<mode>_eos per mode.
    Returns {"<mode>/<subset>": {metric: mean}} plus "<mode>/all"."""
    buckets = defaultdict(lambda: defaultdict(list))
    for r in records:
        for mode in modes:
            s = score_response(r[mode], r[f"{mode}_eos"], r["words"], r["wants_dialogue"])
            for key in (f"{mode}/{r['subset']}", f"{mode}/all"):
                for metric, value in s.items():
                    if value is not None:
                        buckets[key][metric].append(float(value))
    out = {}
    for key, metrics in sorted(buckets.items()):
        out[key] = {m: round(sum(v) / len(v), 4) for m, v in metrics.items()}
        out[key]["n"] = len(metrics["all_words"])
        out[key]["n_dialogue"] = len(metrics.get("dialogue", []))
    return out