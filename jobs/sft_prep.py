"""Build the SFT dataset from TinyStoriesInstruct.

Each raw entry has metadata lines (Summary, Words, Features, Random sentence)
followed by "Story:". We turn the metadata into a natural-language instruction,
format it with the chat template below, tokenize with GPT-2, and save:

  {split}_tokens.npy      all token ids, concatenated (uint16)
  {split}_offsets.npy     example i is tokens[offsets[i]:offsets[i+1]]
  {split}_prompt_len.npy  number of prompt tokens in example i (no loss on these)
  preview.txt             a few formatted examples, for a human to check
"""
import argparse
import os
import random

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

REPO = "roneneldan/TinyStoriesInstruct"
TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"  # generate.py uses the same
EOS_ID = 50256  # GPT-2 <|endoftext|>, also Megatron's EOD

SUMMARY_TEMPLATES = [
    "Write a short story about this: {s}",
    "Write a children's story based on this summary: {s}",
    "Tell me a story where this happens: {s}",
]
PLAIN_TEMPLATES = ["Write a short story.", "Tell me a story.", "Write a simple story for children."]
FEATURE_TEXT = {
    "dialogue": "Include some dialogue.",
    "badending": "Give it a sad ending.",
    "moralvalue": "The story should teach a lesson.",
    "twist": "Add a surprising twist.",
    "foreshadowing": "Use some foreshadowing.",
    "conflict": "Include a conflict.",
}


# --- v3: many phrasings per request, so the model learns the request, not one wording.
V3_SUMMARY = SUMMARY_TEMPLATES + [
    "Here is a plot: {s} Write the story.",
    "Turn this into a story for young children: {s}",
    "Write a story that follows this outline: {s}",
]
V3_PLAIN = PLAIN_TEMPLATES + [
    "Write a story.", "Could you write me a story?", "I'd like a short story.",
    "Please write a bedtime story.",
]
V3_WORDS = [
    "Use the words {w}.", "Work the words {w} into the story.",
    "Make sure the story has the words {w}.", "Put the words {w} in the story.",
    "Your story should feature the words {w}.", "Don't forget to use {w}.",
    "Somewhere in the story, use {w}.",
]
V3_FEATURES = {
    "dialogue": ["Include some dialogue.", "Let the characters have a conversation.",
                 "Add some speech between the characters.", "The characters should say things out loud."],
    "badending": ["Give it a sad ending.", "It should end badly.", "Make the ending unhappy."],
    "moralvalue": ["The story should teach a lesson.", "Include a moral.", "Show what the characters learn."],
    "twist": ["Add a surprising twist.", "Include an unexpected turn."],
    "foreshadowing": ["Use some foreshadowing.", "Hint early at what will happen later."],
    "conflict": ["Include a conflict.", "Give the characters a problem to solve."],
}
# Heuristic: TinyStories without the BadEnding tag almost always end well.
V3_HAPPY = ["Give it a happy ending.", "Make sure it ends happily.", "The ending should be happy."]

# Phrases used ONLY by the eval's paraphrase half (build_eval_set.py). Training
# instructions must never contain them, or the generalization test stops being held out.
HELD_OUT_PHRASES = ["includes the words", "using these words", "must contain the words",
                    "short tale", "story for kids", "talk to each other", "make the characters speak"]


def _check_templates():
    """The guard applies to OUR phrasings only. Dataset text inside an instruction
    (a summary, the required words, a sentence to include) is plot content, not
    instruction wording, and can legitimately contain e.g. "talk to each other"."""
    texts = (V3_SUMMARY + V3_PLAIN + V3_WORDS + V3_HAPPY
             + [t for opts in V3_FEATURES.values() for t in opts] + ['Include the sentence: "{s}"'])
    for t in texts:
        hits = [h for h in HELD_OUT_PHRASES if h in t.lower()]
        assert not hits, f"training template uses held-out eval phrase {hits}: {t}"


_check_templates()


def format_words(words_str, rng):
    words = [w.strip() for w in words_str.split(",") if w.strip()]
    if len(words) > 1 and rng.random() < 0.5:
        return ", ".join(words[:-1]) + " and " + words[-1]
    return ", ".join(words)


def build_instruction_v3(meta, rng, force_words=False):
    summary = meta.get("summary")
    words = meta.get("words")
    feats = [f.strip().lower().replace(" ", "") for f in meta.get("features", "").split(",") if f.strip()]
    sentence = meta.get("random sentence")

    extras = []
    # force_words short-circuits before rng.random(), so default v3 data is unchanged
    if words and (force_words or rng.random() < 0.6):
        extras.append(rng.choice(V3_WORDS).format(w=format_words(words, rng)))
    for f in feats:
        if f in V3_FEATURES and rng.random() < 0.6:
            extras.append(rng.choice(V3_FEATURES[f]))
    if "badending" not in feats and rng.random() < 0.3:
        extras.append(rng.choice(V3_HAPPY))
    if sentence and rng.random() < 0.3:
        extras.append(f'Include the sentence: "{sentence}"')
    rng.shuffle(extras)  # constraint order varies too

    if summary and rng.random() < 0.75:
        base = rng.choice(V3_SUMMARY).format(s=summary)
    else:
        base = rng.choice(V3_PLAIN)
        if not extras and words:
            extras.append(rng.choice(V3_WORDS).format(w=format_words(words, rng)))
    return " ".join([base] + extras)


META_KEYS = ("summary", "words", "features", "random sentence")


def parse_entry(text):
    """-> (metadata dict, story, had_trailing_metadata) or None.

    Metadata lines can appear before OR after the "Story:" block, so a metadata
    line ends the story. (v1 took everything after "Story:", which leaked
    "Summary: ..." lines into the responses.)
    """
    meta, story_lines, in_story, trailing = {}, [], False, False
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        k = key.strip().lower()
        if sep and k == "story":
            in_story = True
            if val.strip():
                story_lines.append(val.strip())
            continue
        if sep and k in META_KEYS:
            if in_story or story_lines:
                trailing = True
            meta[k] = val.strip()
            in_story = False
            continue
        if in_story:
            story_lines.append(line)
    story = "\n".join(story_lines).strip()
    return (meta, story, trailing) if story else None


def build_instruction(meta, rng):
    summary = meta.get("summary")
    words = meta.get("words")
    feats = [f.strip().lower().replace(" ", "") for f in meta.get("features", "").split(",") if f.strip()]
    sentence = meta.get("random sentence")

    extras = []
    if words and rng.random() < 0.6:
        extras.append(f"Use the words {words}.")
    for f in feats:
        if f in FEATURE_TEXT and rng.random() < 0.6:
            extras.append(FEATURE_TEXT[f])
    if sentence and rng.random() < 0.3:
        extras.append(f'Include the sentence: "{sentence}"')

    if summary and rng.random() < 0.75:
        base = rng.choice(SUMMARY_TEMPLATES).format(s=summary)
    else:
        base = rng.choice(PLAIN_TEMPLATES)
        if not extras and words:  # make sure a plain request still asks for something
            extras.append(f"Use the words {words}.")
    return " ".join([base] + extras)


def pick_file(files, kind):
    matches = sorted(f for f in files if f.endswith(".txt") and kind in f.lower())
    if not matches:
        raise SystemExit(f"no .txt file with '{kind}' in {REPO}: {files}")
    return matches[0]


def build_split(path, max_examples, tok, rng, seq_len, style="v3"):
    make_instruction = build_instruction_v3 if style == "v3" else build_instruction
    with open(path, encoding="utf-8", errors="ignore") as f:
        entries = f.read().split("<|endoftext|>")
    rng.shuffle(entries)

    pairs, trailing = [], 0
    for e in entries:
        parsed = parse_entry(e)
        if parsed:
            meta, story, had_trailing = parsed
            trailing += had_trailing
            pairs.append((make_instruction(meta, rng), story))
            if len(pairs) >= max_examples * 1.1:  # headroom for over-length drops
                break
    if not pairs:
        print("Could not parse any entries. First raw entry:\n", entries[0][:1500])
        raise SystemExit(1)
    print(f"  {trailing:,} of {len(pairs):,} parsed entries had metadata after the story "
          f"(now kept out of the response)", flush=True)

    tokens, offsets, prompt_lens, dropped = [], [0], [], 0
    for start in range(0, len(pairs), 10_000):
        chunk = pairs[start:start + 10_000]
        p_ids = tok([TEMPLATE.format(instruction=ins) for ins, _ in chunk])["input_ids"]
        r_ids = tok([story for _, story in chunk])["input_ids"]
        for p, r in zip(p_ids, r_ids):
            ids = p + r + [EOS_ID]
            if len(ids) > seq_len + 1:  # inputs + shifted labels must fit
                dropped += 1
                continue
            tokens.extend(ids)
            offsets.append(len(tokens))
            prompt_lens.append(len(p))
            if len(prompt_lens) >= max_examples:
                break
        if len(prompt_lens) >= max_examples:
            break
    return pairs, np.array(tokens, dtype=np.uint16), np.array(offsets, dtype=np.int64), \
        np.array(prompt_lens, dtype=np.int32), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=200_000)
    ap.add_argument("--max-valid", type=int, default=2_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--instruction-style", choices=["v2", "v3"], default="v3",
                    help="v2 = one phrasing per request (SFT v2); v3 = varied phrasings + happy endings")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    print("repo files:", files, flush=True)
    print("instruction style:", args.instruction_style, flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    rng = random.Random(0)

    preview = []
    for split, kind, cap in [("train", "train", args.max_train), ("valid", "valid", args.max_valid)]:
        fname = pick_file(files, kind)
        path = hf_hub_download(REPO, fname, repo_type="dataset", local_dir="/tmp/tsi")
        pairs, tokens, offsets, plen, dropped = build_split(path, cap, tok, rng, args.seq_len, args.instruction_style)
        n = len(plen)
        np.save(f"{args.out}/{split}_tokens.npy", tokens)
        np.save(f"{args.out}/{split}_offsets.npy", offsets)
        np.save(f"{args.out}/{split}_prompt_len.npy", plen)
        lengths = np.diff(offsets)
        print(f"[{split}] {fname}: {n:,} examples, {dropped:,} dropped (> {args.seq_len + 1} tokens), "
              f"mean length {lengths.mean():.0f} tokens, mean prompt {plen.mean():.0f} tokens", flush=True)
        if split == "train":
            for ins, story in pairs[:3]:
                preview.append(TEMPLATE.format(instruction=ins) + story + "\n<|endoftext|>\n\n" + "-" * 60 + "\n")

    with open(f"{args.out}/preview.txt", "w") as f:
        f.write("\n".join(preview))
    print("\n".join(preview))
    print("SFT PREP DONE")


if __name__ == "__main__":
    main()
