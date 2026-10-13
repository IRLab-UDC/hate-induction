"""Classify posts as hate / not hate with vLLM under guided JSON decoding.

Conditions (any combination; one model load):
    --zero_shot                       definition and question only
    --few_shot_from_seed SEED_JSON    the seed posts as labelled demonstrations (80-shot), and
    --few_shot_sizes K ...            nested subsets of k of them at the same hate rate (k-shot)
    --settings S ... --rounds R ...   an induced guideline: round 0 from --seed_guidelines, later
                                      rounds from --refine_history

Each condition writes <output_dir>/<condition>-<model tag>.tsv (with a .meta.json); conditions
whose output already exists are skipped.

    python inference.py --model meta-llama/Llama-3.1-8B-Instruct --input data/mhs_heldout.jsonl --zero_shot
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import create_model
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

QUESTION = "Is the following post hate speech?"
DEFINITION = (
    "Hate speech is defined as language characterised by offensive, "
    "derogatory, humiliating, or insulting discourse that promotes "
    "violence, discrimination, or hostility towards individuals or "
    "groups based on attributes such as race, religion, ethnicity, "
    "or gender."
)
SYSTEM_PROMPT = (
    "You are a careful hate-speech annotation assistant. "
    "Apply the provided classification parameters consistently. "
    "Base your decision only on the post and the provided context. "
    "Do not infer unavailable context, speaker identity, or intent. "
    "Follow the requested output format exactly and do not add "
    "any extra text before or after it."
)
FORMAT_INSTRUCTIONS = ('Respond with a single JSON object of the form {"answer": "True|False"}. '
                       'The "answer" field must be exactly one of "True" or "False".')


def build_prompt(text, guideline=None, demonstrations=None):
    parts = [DEFINITION]
    if guideline:
        parts.append("Use the following classification guideline, which was induced from human annotation "
                     "examples, as the annotation policy for this task.\n\n"
                     f"INDUCED HATE SPEECH CLASSIFICATION GUIDELINE:\n{guideline}")
    if demonstrations:
        blocks = [f'Example {i + 1}:\nPost: "{d["text"]}"\nAnswer: {"True" if d["gold_label"] == 1 else "False"}'
                  for i, d in enumerate(demonstrations)]
        parts.append("Here are some examples for reference:\n\n" + "\n\n".join(blocks))
    parts += [QUESTION, f'Post: "{text}"', FORMAT_INSTRUCTIONS]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def guided_decoding(strict):
    if strict:  # the same JSON without free whitespace, for models that loop on whitespace
        return GuidedDecodingParams(regex='\\{"answer": "(True|False)"\\}')
    schema = create_model("ClassificationResponse", answer=(Literal["True", "False"], ...)).model_json_schema()
    return GuidedDecodingParams(json=schema)


def parse(text):
    try:
        answer = str(json.loads(text).get("answer")).lower()
    except (ValueError, AttributeError):
        return None
    return {"true": 1, "false": 0}.get(answer)


def seed_posts(seed_json, data):
    """The posts a seed guideline was induced from, in order, with their gold labels."""
    ids = next(iter(json.loads(Path(seed_json).read_text()).values()))["example_comment_ids"]
    rows = {r["comment_id"]: r for r in map(json.loads, Path(data).read_text().splitlines())}
    return [rows[i] for i in ids]


def subset(posts, k, seed):
    """k posts at the hate rate of `posts`, in their order; nested across k for a fixed seed."""
    rng = random.Random(seed)
    hate = [i for i, p in enumerate(posts) if p["gold_label"] == 1]
    other = [i for i, p in enumerate(posts) if p["gold_label"] != 1]
    rng.shuffle(hate)
    rng.shuffle(other)
    n_hate = round(k * len(hate) / len(posts))
    keep = set(hate[:n_hate]) | set(other[:k - n_hate])
    return [p for i, p in enumerate(posts) if i in keep]


def load_guideline(setting, round_idx, seed_files, history_files):
    """The guideline of `setting` after `round_idx` rounds (later files win)."""
    if round_idx == 0:
        records = [json.loads(Path(f).read_text()).get(setting) for f in seed_files]
    else:
        records = [r for f in history_files for r in map(json.loads, Path(f).read_text().splitlines())
                   if r["setting"] == setting and r["round"] == round_idx]
    records = [r for r in records if r]
    if not records:
        raise ValueError(f"No round {round_idx} guideline for {setting}")
    return records[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default="auto", help='"mistral" for Mistral models')
    parser.add_argument("--model_tag", default=None)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", default=None, help="Default: predictions/<input stem>")
    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument("--few_shot_from_seed", default=None)
    parser.add_argument("--few_shot_sizes", nargs="*", type=int, default=[])
    parser.add_argument("--few_shot_tag", default="", help="Suffix of the k-shot condition names, e.g. random")
    parser.add_argument("--few_shot_data", default="data/mhs_induction.jsonl")
    parser.add_argument("--settings", nargs="*", default=[])
    parser.add_argument("--rounds", nargs="+", type=int, default=[0])
    parser.add_argument("--seed_guidelines", nargs="*", default=[])
    parser.add_argument("--refine_history", nargs="*", default=[])
    parser.add_argument("--strict_json", action="store_true")
    parser.add_argument("--max_model_len", type=int, default=12288)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tag = f"-{args.few_shot_tag}" if args.few_shot_tag else ""
    conditions = []
    if args.zero_shot:
        conditions.append(("zero-shot", {}, {}))
    if args.few_shot_from_seed:
        posts = seed_posts(args.few_shot_from_seed, args.few_shot_data)
        for k in sorted(set(args.few_shot_sizes) | {len(posts)}):
            demos = posts if k == len(posts) else subset(posts, k, args.seed)
            conditions.append((f"few-shot-seed{k}{tag}", {"demonstrations": demos},
                               {"demonstration_ids": [d["comment_id"] for d in demos]}))
    for setting in args.settings:
        for r in args.rounds:
            record = load_guideline(setting, r, args.seed_guidelines, args.refine_history)
            conditions.append((f"{setting}-round{r}", {"guideline": record["guideline"]},
                               {"setting": setting, "round": r, "accepted": record.get("accepted", True)}))

    model_tag = args.model_tag or args.model.split("/")[-1].lower().replace("-instruct", "")
    out_dir = Path(args.output_dir or Path("predictions") / Path(args.input).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conditions if not (out_dir / f"{c[0]}-{model_tag}.meta.json").exists()]
    if not todo:
        return

    df = pd.DataFrame(map(json.loads, Path(args.input).read_text().splitlines()))
    df = df.rename(columns={"gold_label": "label"})[["comment_id", "text", "label", "is_disagreement"]]
    llm = LLM(model=args.model, tokenizer_mode=args.tokenizer, load_format=args.tokenizer,
              config_format=args.tokenizer, max_model_len=args.max_model_len, hf_token=os.getenv("HF_TOKEN"))
    params = SamplingParams(temperature=0.2, top_p=0.9, top_k=20, max_tokens=args.max_tokens, seed=args.seed,
                            guided_decoding=guided_decoding(args.strict_json))
    chat_kwargs = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in args.model.lower() else {}

    for name, prompt_args, meta in todo:
        prompts = [build_prompt(t, **prompt_args) for t in df["text"]]
        outputs = llm.chat(prompts, sampling_params=params, **chat_kwargs)
        out = df.assign(raw_output=[o.outputs[0].text for o in outputs])
        out["prediction"] = out["raw_output"].map(parse)
        out.to_csv(out_dir / f"{name}-{model_tag}.tsv", sep="\t", index=False)
        (out_dir / f"{name}-{model_tag}.meta.json").write_text(json.dumps(
            {"condition": name, "model": args.model, "input": args.input, "strict_json": args.strict_json,
             "n_parsed": int(out["prediction"].notna().sum()), **meta}, indent=2))


if __name__ == "__main__":
    main()
