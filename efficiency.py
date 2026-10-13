"""Inference cost of zero-shot, 80-shot and guideline prompts for one classifier.

On the same --n_posts held-out posts, with prefix caching off: mean prompt tokens per post, and
posts labelled per second in one offline batch (after a warm-up batch). Prompts and decoding are
those of inference.py. Rows are appended to --output_csv.

    python efficiency.py --model meta-llama/Llama-3.1-8B-Instruct --few_shot_from_seed seed.json \
        --guideline guidelines/disagreement/targets/round_10.txt
"""

import argparse
import csv
import os
import time
from pathlib import Path

import pandas as pd
import torch
from vllm import LLM, SamplingParams

from inference import build_prompt, guided_decoding, seed_posts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default="auto", help='"mistral" for Mistral models')
    parser.add_argument("--input", default="data/mhs_heldout.jsonl")
    parser.add_argument("--few_shot_from_seed", required=True)
    parser.add_argument("--few_shot_data", default="data/mhs_induction.jsonl")
    parser.add_argument("--guideline", required=True, help="Text file with the guideline")
    parser.add_argument("--n_posts", type=int, default=1000)
    parser.add_argument("--n_warmup", type=int, default=16)
    parser.add_argument("--max_model_len", type=int, default=12288)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_csv", default="results/efficiency.csv")
    args = parser.parse_args()

    df = pd.read_json(args.input, lines=True)
    posts = df.sample(n=min(args.n_posts, len(df)), random_state=0)["text"].tolist()
    demos = seed_posts(args.few_shot_from_seed, args.few_shot_data)
    guideline = Path(args.guideline).read_text().strip()
    conditions = {"zero-shot": {}, f"few-shot-seed{len(demos)}": {"demonstrations": demos},
                  "guideline": {"guideline": guideline}}

    llm = LLM(model=args.model, tokenizer_mode=args.tokenizer, load_format=args.tokenizer,
              config_format=args.tokenizer, max_model_len=args.max_model_len, enable_prefix_caching=False,
              hf_token=os.getenv("HF_TOKEN"))
    params = SamplingParams(temperature=0.2, top_p=0.9, top_k=20, max_tokens=args.max_tokens, seed=args.seed,
                            guided_decoding=guided_decoding(False))
    chat_kwargs = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in args.model.lower() else {}

    rows = []
    for name, prompt_args in conditions.items():
        prompts = [build_prompt(t, **prompt_args) for t in posts]
        llm.chat(prompts[:args.n_warmup], sampling_params=params, use_tqdm=False, **chat_kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = llm.chat(prompts, sampling_params=params, use_tqdm=False, **chat_kwargs)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        rows.append({"model": args.model, "condition": name, "n_posts": len(prompts),
                     "prompt_tokens_mean": sum(len(o.prompt_token_ids) for o in outputs) / len(outputs),
                     "posts_per_second": len(prompts) / seconds})

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
