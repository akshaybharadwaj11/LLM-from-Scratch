"""Pick one (chosen, rejected) pair from several sampled responses to the same prompt.

chosen    uses every required word, ends cleanly, no repeated sentence
rejected  misses at least one required word; when possible also clean and
          non-repeating, so the pair differs mainly in word use
Among all valid combinations, the pair closest in length wins (ties: the
rejected response with the highest word recall, i.e. the nearest miss).
Length matching matters: DPO readily learns "longer is better" if chosen
responses are systematically longer, since longer stories hit more words.
"""
from eval_metrics import score_response


def select_pair(samples, words, wants_dialogue):
    """samples: [{"ids", "text", "ended"}]. Returns (pair or None, reason)."""
    scored = [(s, score_response(s["text"], s["ended"], words, wants_dialogue)) for s in samples]
    good = [(s, m) for s, m in scored if m["all_words"] and m["clean_end"] and not m["repeat"]]
    bad = [(s, m) for s, m in scored if not m["all_words"]]
    if not good:
        return None, "no_passing_sample"
    if not bad:
        return None, "all_samples_pass"
    tidy = [(s, m) for s, m in bad if m["clean_end"] and not m["repeat"]]
    if tidy:
        bad = tidy

    (c, cm), (r, rm) = min(
        ((g, b) for g in good for b in bad),
        key=lambda gb: (abs(gb[0][1]["words"] - gb[1][1]["words"]), -gb[1][1]["word_recall"]),
    )
    return {"chosen": c, "rejected": r, "chosen_metrics": cm, "rejected_metrics": rm}, "ok"
