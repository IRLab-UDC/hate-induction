"""HateXplain (out-of-domain evaluation) in the format of build_mhs.py: data/hatexplain.jsonl.

Gold label: hate if at least two of the three annotators chose hatespeech (offensive counts as not
hate); posts without a majority label are left out. individual_labels: 2 = hatespeech, 0 = offensive
or normal. is_disagreement: the annotators do not all agree on hate vs not hate. target_<field>: the
communities named by at least two annotators, mapped to MHS target values.

    python build_hatexplain.py
"""

import json
from collections import Counter

from utils import DATA

# HateXplain community -> (MHS target field, MHS value)
TARGET_MAP = {
    "African": ("race", "black"), "Arab": ("race", "middle_eastern"), "Asian": ("race", "asian"),
    "Caucasian": ("race", "white"), "Hispanic": ("race", "latinx"),
    "Islam": ("religion", "muslim"), "Jewish": ("religion", "jewish"), "Christian": ("religion", "christian"),
    "Hindu": ("religion", "hindu"), "Buddhism": ("religion", "buddhist"), "Nonreligious": ("religion", "atheist"),
    "Women": ("gender", "women"), "Men": ("gender", "men"),
    "Homosexual": ("sexuality", "gay"), "Heterosexual": ("sexuality", "straight"),
    "Bisexual": ("sexuality", "bisexual"),
    "Refugee": ("origin", "immigrant"),
    "Disability": ("disability", "disabled"),
}
FIELDS = ["race", "religion", "gender", "sexuality", "origin", "disability", "age"]


def targets(annotators):
    votes = Counter(TARGET_MAP[c] for a in annotators for c in set(a.get("target") or []) if c in TARGET_MAP)
    out = {f: None for f in FIELDS}
    for (field, value), n in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if n >= 2 and out[field] is None:
            out[field] = value
    return out


def main():
    data = json.loads((DATA / "hatexplain" / "dataset.json").read_text())
    with open(DATA / "hatexplain.jsonl", "w", encoding="utf-8") as f:
        for post_id, post in data.items():
            labels = [a["label"] for a in post["annotators"]]
            top, top_n = Counter(labels).most_common(1)[0]
            if top_n < 2:
                continue
            n_hate = labels.count("hatespeech")
            majority_frac = max(n_hate, len(labels) - n_hate) / len(labels)
            row = {"comment_id": post_id, "text": " ".join(post["post_tokens"]),
                   "gold_label": int(top == "hatespeech"),
                   "individual_labels": [2.0 if lab == "hatespeech" else 0.0 for lab in labels],
                   "n_annotators": len(labels), "majority_frac": majority_frac,
                   "is_disagreement": majority_frac < 0.75,
                   **{f"target_{k}": v for k, v in targets(post["annotators"]).items()}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
