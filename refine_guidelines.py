"""Refine seed guidelines over rounds of new posts from the same induction pool.

Round N shows each setting its current guideline and --batch_size posts sampled with seed
--seed + N from the pool posts not used before (the same batch for every setting). A revision that
fails a quality check is regenerated at the next --retry_temperatures; one whose only problem is
having more criteria than the format's targets (15 / 10) is first condensed by a consolidation
call. If every attempt fails, the round keeps the previous guideline. The guideline after every
round is written to <output_json stem>_history.jsonl; --resume continues an interrupted run.

    python refine_guidelines.py --seed_json seed.json --output_json refined.json --n_rounds 10
"""

import argparse
import json
import random
from pathlib import Path

from utils import (DATA, SETTINGS, PostIndex, build_consolidate_prompt, build_messages, build_refine_prompt,
                   format_examples, generate, guideline_problems, guideline_stats, invented_quotes, load_llm,
                   load_pool, save_json)

TARGET_HATE, TARGET_NOT_HATE = 15, 10


def sample_batches(pool, seen_ids, batch_size, n_rounds, base_seed):
    available = sorted((r for r in pool if r["comment_id"] not in seen_ids), key=lambda r: r["comment_id"])
    batches = []
    for round_idx in range(1, n_rounds + 1):
        if not available:
            break
        batch = random.Random(base_seed + round_idx).sample(available, min(batch_size, len(available)))
        used = {r["comment_id"] for r in batch}
        available = [r for r in available if r["comment_id"] not in used]
        batches.append(batch)
    return batches


def revise(llm, settings, prompts, previous, posts, args, round_idx):
    """One accepted revision per setting, or None when every attempt fails."""
    temperatures = [0.2] + args.retry_temperatures
    result = {s: {"guideline": None, "consolidated": False, "attempts": []} for s in settings}
    pending = list(range(len(settings)))
    for attempt, temperature in enumerate(temperatures):
        if not pending:
            break
        texts, truncated = generate(llm, [prompts[i] for i in pending], args.max_tokens, temperature=temperature,
                                    seed=args.seed * 1000 + round_idx * 10 + attempt)
        retry, condense = [], []
        for i, text, trunc in zip(pending, texts, truncated):
            s = settings[i]
            problems = guideline_problems(s, text, trunc, previous=previous[s], posts=posts[s])
            stats = guideline_stats(text)
            result[s]["attempts"].append({"temperature": temperature, "problems": problems, **stats})
            if any("criteria (max" not in p for p in problems):
                retry.append(i)
            elif stats["n_hate_criteria"] > TARGET_HATE or stats["n_not_hate_criteria"] > TARGET_NOT_HATE:
                condense.append((i, text, problems))
            elif problems:
                retry.append(i)
            else:
                result[s]["guideline"] = text
        if condense:
            c_prompts = [build_messages(build_consolidate_prompt(settings[i], text, TARGET_HATE, TARGET_NOT_HATE))
                         for i, text, _ in condense]
            c_texts, c_truncated = generate(llm, c_prompts, args.max_tokens, temperature=0.2,
                                            seed=args.seed * 1000 + round_idx * 10 + attempt + 5)
            for (i, text, problems), c_text, c_trunc in zip(condense, c_texts, c_truncated):
                s = settings[i]
                before, after = guideline_stats(text), guideline_stats(c_text)
                c_problems = guideline_problems(s, c_text, c_trunc, previous=previous[s], posts=posts[s])
                if invented_quotes(c_text, text, previous[s]):
                    c_problems.append("invented quotes")
                if (after["n_hate_criteria"] >= before["n_hate_criteria"]
                        and after["n_not_hate_criteria"] >= before["n_not_hate_criteria"]):
                    c_problems.append("did not condense")
                result[s]["attempts"][-1]["consolidation"] = {"problems": c_problems, **after}
                if not c_problems:
                    result[s].update(guideline=c_text, consolidated=True)
                elif not problems:
                    result[s]["guideline"] = text
                else:
                    retry.append(i)
        pending = sorted(retry)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--setting", nargs="+", choices=list(SETTINGS), help="Default: every setting in --seed_json")
    parser.add_argument("--data", default=str(DATA / "mhs_induction.jsonl"))
    parser.add_argument("--model", default="unsloth/Llama-3.3-70B-Instruct-bnb-4bit")
    parser.add_argument("--batch_size", type=int, default=80)
    parser.add_argument("--n_rounds", type=int, default=10)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--retry_temperatures", nargs="*", type=float, default=[0.5, 0.7, 0.9, 0.5, 0.7, 0.9])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seeds = json.loads(Path(args.seed_json).read_text())
    settings = args.setting or list(seeds)
    pool = load_pool(args.data, settings)
    text_by_id = {r["comment_id"]: r["text"] for r in pool}
    batches = sample_batches(pool, {c for s in settings for c in seeds[s]["example_comment_ids"]},
                             args.batch_size, args.n_rounds, args.seed)
    current = {s: seeds[s]["guideline"] for s in settings}
    shown = {s: list(seeds[s]["example_comment_ids"]) for s in settings}

    history_path = Path(args.output_json).with_name(Path(args.output_json).stem + "_history.jsonl")
    done = []
    if args.resume and history_path.exists():
        records = [json.loads(l) for l in history_path.read_text().splitlines() if l.strip()]
        for round_idx in range(1, len(batches) + 1):
            row = {r["setting"]: r for r in records if r["round"] == round_idx}
            if set(row) != set(settings):
                break
            done += [row[s] for s in settings]
        for r in done:
            current[r["setting"]] = r["guideline"]
            shown[r["setting"]] += r["example_comment_ids"]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done))

    n_done = len(done) // len(settings)
    llm = load_llm(args.model) if n_done < len(batches) else None
    with open(history_path, "a", encoding="utf-8") as f:
        for round_idx, batch in enumerate(batches[n_done:], start=n_done + 1):
            batch_ids = [r["comment_id"] for r in batch]
            prompts = [build_messages(build_refine_prompt(s, current[s], format_examples(s, batch))) for s in settings]
            posts = {s: PostIndex({c: text_by_id[c] for c in shown[s] + batch_ids}) for s in settings}
            result = revise(llm, settings, prompts, current, posts, args, round_idx)
            for s in settings:
                accepted = result[s]["guideline"] is not None
                if accepted:
                    current[s] = result[s]["guideline"]
                shown[s] += batch_ids
                f.write(json.dumps({"setting": s, "round": round_idx, "n_examples_cumulative": len(shown[s]),
                                    "example_comment_ids": batch_ids, "accepted": accepted,
                                    "consolidated": result[s]["consolidated"], "attempts": result[s]["attempts"],
                                    "guideline": current[s]}, ensure_ascii=False) + "\n")
            f.flush()

    save_json({s: {"setting": s, "round": len(batches), "example_comment_ids": shown[s], "guideline": current[s]}
               for s in settings}, args.output_json)


if __name__ == "__main__":
    main()
