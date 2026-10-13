"""Score inference.py predictions and test differences with a paired bootstrap.

For every run (condition x classifier) and subset of posts (all, disagreement, agreement):
macro-F1 and hate-class precision, recall and predicted rate. Each run is compared with a
reference run of the same classifier by a two-sided paired bootstrap over posts, with a Holm
correction per classifier and subset:
    --reference zero-shot   every run against zero-shot (default)
    --reference pool        every run induced from or drawn from unanimous or random posts
                            against its counterpart from disagreement posts
Unparsed predictions count as wrong.

    python eval.py --pred_dir predictions/mhs_heldout --output results/mhs_heldout.csv
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

POOL = re.compile(r"(_random|_consensus)(?=-round)|-(random|consensus)$")


def macro_f1(y, p):
    """Macro-F1 of each row of (n_boot, n) arrays, or of two 1-D arrays."""
    y, p = np.atleast_2d(y), np.atleast_2d(p)
    f1 = []
    for c in (0, 1):
        tp = ((y == c) & (p == c)).sum(axis=1)
        denom = (y == c).sum(axis=1) + (p == c).sum(axis=1)
        f1.append(np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom > 0))
    return (f1[0] + f1[1]) / 2


def bootstrap(y, p, n_boot, seed=0, chunk=500):
    """Macro-F1 on n_boot resamples; the resamples depend only on (len(y), n_boot, seed)."""
    rng, out = np.random.default_rng(seed), []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, len(y), size=(min(chunk, n_boot - start), len(y)))
        out.append(macro_f1(y[idx], p[idx]))
    return np.concatenate(out)


def holm(p):
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def load_runs(pred_dir):
    runs = {}
    for meta in sorted(Path(pred_dir).glob("*.meta.json")):
        condition = json.loads(meta.read_text())["condition"]
        model = meta.name[len(condition) + 1:-len(".meta.json")]
        df = pd.read_csv(meta.with_suffix("").with_suffix(".tsv"), sep="\t")
        gold = df["label"].astype(int).to_numpy()
        pred = np.where(df["prediction"].isna(), 1 - gold, df["prediction"]).astype(int)
        dis = df["is_disagreement"].astype(str).str.lower().eq("true").to_numpy()
        runs[model, condition] = (gold, pred, {"all": np.ones(len(df), bool), "disagreement": dis, "agreement": ~dis})
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", choices=["zero-shot", "pool"], default="zero-shot")
    parser.add_argument("--conditions", default=".*", help="Regex: the runs to score and test (one Holm family)")
    parser.add_argument("--n_boot", type=int, default=10000)
    args = parser.parse_args()

    runs = load_runs(args.pred_dir)
    rows = []
    for (model, condition), (gold, pred, subsets) in runs.items():
        if not re.fullmatch(args.conditions, condition):
            continue
        reference = "zero-shot" if args.reference == "zero-shot" else POOL.sub("", condition)
        if reference == condition or (model, reference) not in runs:
            reference = None
        for subset, mask in subsets.items():
            y, p = gold[mask], pred[mask]
            row = {"model": model, "condition": condition, "subset": subset, "n": int(mask.sum()),
                   "macro_f1": float(macro_f1(y, p)[0]),
                   "hate_precision": float((y[p == 1] == 1).mean()) if (p == 1).any() else 0.0,
                   "hate_recall": float((p[y == 1] == 1).mean()), "predicted_hate": float(p.mean()),
                   "reference": reference}
            if reference:
                ref = runs[model, reference][1][mask]
                diff = bootstrap(y, p, args.n_boot) - bootstrap(y, ref, args.n_boot)
                row["delta"] = row["macro_f1"] - float(macro_f1(y, ref)[0])
                row["p"] = min(1.0, max(2 * min(np.mean(diff <= 0), np.mean(diff >= 0)), 1 / args.n_boot))
            rows.append(row)

    df = pd.DataFrame(rows)
    if "p" in df:
        tested = df["p"].notna()
        df.loc[tested, "p_holm"] = (df[tested].groupby(["model", "subset"])["p"]
                                    .transform(lambda p: holm(p.to_numpy())))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
