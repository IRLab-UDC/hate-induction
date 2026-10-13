"""Aggregate Measuring Hate Speech annotations to one row per post.

The annotations of each split are listed in data/mhs_splits.csv (with each post's pool and platform).
The held-out posts share no post (by id or normalised text) with the induction posts.

    data/mhs_induction.jsonl            the induction posts
    data/mhs_heldout.jsonl              the held-out posts
    data/mhs_heldout_no-<platform>.jsonl  the held-out posts not from <platform> (platform transfer)

Each row has the post's annotations (individual_labels: 0 = no, 1 = unclear, 2 = yes), the gold
label (hate_speech_score > 0.5), the modal answer of each target field, the annotators'
characteristics as aligned lists, and is_disagreement (fewer than 75% of the annotators give the
most common answer). Posts with fewer than 3 annotators are left out.

    python build_mhs.py
"""

import json

import pandas as pd

from utils import DATA, PLATFORMS, load_platforms

IRT_COLUMNS = {"annotator_severity", "annotator_infitms", "annotator_outfitms"}


def aggregate(df):
    targets = [c for c in df.columns if c.startswith("target_")]
    annotators = [c for c in df.columns if c.startswith("annotator_") and c not in IRT_COLUMNS]
    rows = []
    for comment_id, group in df.groupby("comment_id"):
        if len(group) < 3:
            continue
        labels = group["hatespeech"]
        majority_frac = float(labels.value_counts(normalize=True).max())
        score = float(group["hate_speech_score"].iloc[0])
        row = {"comment_id": int(comment_id), "text": group["text"].iloc[0], "n_annotators": len(group),
               "gold_label": int(score > 0.5), "score_mean": score, "majority_frac": majority_frac,
               "individual_labels": labels.tolist(), "is_disagreement": majority_frac < 0.75}
        for c in targets:
            mode = group[c].mode()
            row[c] = mode.iloc[0] if not mode.empty else None
        for c in annotators:
            row[f"{c}_list"] = group[c].tolist()
        rows.append({k: [none_if_nan(x) for x in v] if isinstance(v, list) else none_if_nan(v) for k, v in row.items()})
    return rows


def none_if_nan(value):
    return None if pd.isna(value) else value


def write(rows, name):
    with open(DATA / name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)


def main():
    splits = pd.read_csv(DATA / "mhs_splits.csv")
    df = splits.merge(pd.read_csv(DATA / "MHS_full_cols.csv"), on=["comment_id", "annotator_id"], how="left")
    induction = aggregate(df[df["split"] == "induction"])
    heldout = aggregate(df[df["split"] == "heldout"])
    write(induction, "mhs_induction.jsonl")
    write(heldout, "mhs_heldout.jsonl")
    platform_of = load_platforms()
    for p in PLATFORMS:
        write([r for r in heldout if platform_of.get(r["comment_id"]) != p], f"mhs_heldout_no-{p}.jsonl")


if __name__ == "__main__":
    main()
