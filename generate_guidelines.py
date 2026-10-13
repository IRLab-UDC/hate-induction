"""Induce a seed guideline (round 0) per setting from 80 posts of the induction pool.

All settings in one call share the same posts, so they must share one pool. An output that fails
a quality check (utils.guideline_problems, including quote grounding) is regenerated at each
--retry_temperatures in turn; a setting whose every attempt fails is not saved.

    python generate_guidelines.py --setting majority_label votes votes_targets --output_json seed.json
"""

import argparse

from utils import (DATA, SETTINGS, PostIndex, build_messages, build_seed_prompt, format_examples, generate,
                   guideline_problems, load_llm, load_pool, save_json, shuffled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", nargs="+", required=True, choices=list(SETTINGS))
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--data", default=str(DATA / "mhs_induction.jsonl"))
    parser.add_argument("--model", default="unsloth/Llama-3.3-70B-Instruct-bnb-4bit")
    parser.add_argument("--n_examples", type=int, default=80)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--retry_temperatures", nargs="*", type=float,
                        default=[0.5, 0.7, 0.9, 0.5, 0.7, 0.9, 0.5, 0.7, 0.9])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples = shuffled(load_pool(args.data, args.setting), args.seed)[:args.n_examples]
    prompts = [build_messages(build_seed_prompt(s, format_examples(s, examples))) for s in args.setting]
    posts = PostIndex({r["comment_id"]: r["text"] for r in examples})
    llm = load_llm(args.model)

    guidelines, truncated = generate(llm, prompts, args.max_tokens)
    attempts = {s: [{"temperature": 0.2, "problems": guideline_problems(s, g, t, posts=posts)}]
                for s, g, t in zip(args.setting, guidelines, truncated)}
    for k, temperature in enumerate(args.retry_temperatures, start=1):
        failing = [i for i, s in enumerate(args.setting) if attempts[s][-1]["problems"]]
        if not failing:
            break
        new, new_truncated = generate(llm, [prompts[i] for i in failing], args.max_tokens,
                                      temperature=temperature, seed=args.seed + k)
        for i, g, t in zip(failing, new, new_truncated):
            s = args.setting[i]
            attempts[s].append({"temperature": temperature, "problems": guideline_problems(s, g, t, posts=posts)})
            guidelines[i] = g

    passed = {s: g for s, g in zip(args.setting, guidelines) if not attempts[s][-1]["problems"]}
    for s in set(args.setting) - set(passed):
        print(f"{s}: no attempt passed the checks ({'; '.join(attempts[s][-1]['problems'])})")
    save_json({s: {"setting": s, "round": 0, "n_examples_shown": len(examples),
                   "example_comment_ids": [r["comment_id"] for r in examples],
                   "attempts": attempts[s], "guideline": g} for s, g in passed.items()}, args.output_json)


if __name__ == "__main__":
    main()
