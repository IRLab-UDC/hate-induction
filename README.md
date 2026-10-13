# Guideline Induction for Hate Speech Classification

Code and prompts for the paper *Guideline Induction for Hate Speech Classification* (anonymous submission).

**Content warning:** the data, prompts and induced guidelines contain hateful and offensive
language.

An LLM (the *guideline writer*) induces a hate speech classification guideline from annotated
posts and refines it over further batches of posts. LLM classifiers then use the guideline as
their annotation policy.

| Setting | Setting name in the code |
|---|---|
| Label | `majority_label` |
| Votes | `votes` |
| Targets | `votes_targets` |
| Demographics | `votes_targets_demographics_explicit` |

| Induction pool | Suffix of the setting name | Example |
|---|---|---|
| Disagreement posts | none | `votes_targets` |
| Unanimous posts | `_consensus` | `votes_targets_consensus` |
| Random posts | `_random` | `votes_targets_random` |
| Disagreement posts of one platform | `_src_<platform>` | `votes_targets_src_reddit` |

| File | Purpose |
|---|---|
| `utils.py` | Settings, pools, guideline-writer prompts, quality checks |
| `build_mhs.py`, `build_hatexplain.py` | Data preparation |
| `generate_guidelines.py` | Seed guideline from 80 posts |
| `refine_guidelines.py` | Refinement rounds of 80 new posts |
| `inference.py` | Classification: zero-shot, *k*-shot or a guideline |
| `eval.py` | Macro-F1, paired bootstrap tests, Holm correction |
| `efficiency.py` | Prompt tokens and throughput |

## Requirements

Python 3.12 and a GPU:

```
pip install vllm==0.11.0 transformers==4.57.3 torch pydantic pandas numpy
```

Guideline writer: `unsloth/Llama-3.3-70B-Instruct-bnb-4bit`. Classifiers:
`meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-14B`, `mistralai/Mistral-Nemo-Instruct-2407`,
`microsoft/Phi-4-mini-instruct`, `allenai/Olmo-3.1-32B-Instruct`.

## Data

`data/mhs_splits.csv` lists the Measuring Hate Speech annotations (`comment_id`, `annotator_id`)
of the induction and held-out posts, with the post's `pool` (`disagreement`: fewer than 75% of
the annotators agree; `unanimous`; `agreement`: the rest) and `platform`. The random pool is
every induction post. Place the MHS annotations in `data/MHS_full_cols.csv`, then:

```bash
mkdir -p data/hatexplain
curl -L -o data/hatexplain/dataset.json \
    https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json
python build_mhs.py         # mhs_induction.jsonl, mhs_heldout.jsonl, mhs_heldout_no-<platform>.jsonl
python build_hatexplain.py  # hatexplain.jsonl
```

## Guideline induction

One call per pool (settings in a call share the same posts); Demographics needs a longer output:

```bash
python generate_guidelines.py --setting majority_label votes votes_targets --output_json seed.json
python generate_guidelines.py --setting votes_targets_demographics_explicit --max_tokens 3072 \
    --output_json seed_demographics.json
python refine_guidelines.py --seed_json seed.json --output_json refined.json
python refine_guidelines.py --seed_json seed_demographics.json --output_json refined_demographics.json
```

## Classification and evaluation

```bash
python inference.py --model meta-llama/Llama-3.1-8B-Instruct --input data/mhs_heldout.jsonl \
    --zero_shot --few_shot_from_seed seed.json --few_shot_sizes 10 \
    --settings majority_label votes votes_targets votes_targets_demographics_explicit --rounds 0 10 \
    --seed_guidelines seed.json seed_demographics.json \
    --refine_history refined_history.jsonl refined_demographics_history.jsonl
python eval.py --pred_dir predictions/mhs_heldout --output results/mhs_heldout.csv
python eval.py --pred_dir predictions/mhs_heldout --output results/pools.csv --reference pool
python efficiency.py --model meta-llama/Llama-3.1-8B-Instruct --few_shot_from_seed seed.json \
    --guideline guidelines/disagreement/targets/round_10.txt
```

Mistral-Nemo needs `--tokenizer mistral`. For the seed posts of the unanimous and random pools,
`--few_shot_tag consensus` or `random` names the *k*-shot runs.

## Prompts

`prompts/` contains every prompt; placeholders are in angle brackets.

| File | Used in |
|---|---|
| `definition.txt` | All prompts (the hate speech definition) |
| `induction/system.txt` | Guideline writer, every step |
| `induction/seed_<condition>.txt` | Seed guideline (disagreement and random pools) |
| `induction/seed_<condition>_unanimous.txt` | Seed guideline from unanimous posts (no disagreement sections) |
| `refinement/refine_<condition>[_unanimous].txt` | Refinement rounds |
| `refinement/consolidate.txt` | Condensing a revision with too many criteria |
| `classification/system.txt` | Classifier system prompt |
| `classification/user_zero_shot.txt`, `user_k_shot.txt`, `user_guideline.txt` | Classifier user message |

## Induced guidelines

The induced guidelines are released as a gated dataset at `<ANON>/hate-induction-guidelines`. Download
it into `guidelines/`:

```bash
huggingface-cli download <ANON>/hate-induction-guidelines --repo-type dataset --local-dir guidelines
```

`guidelines/<pool>/<condition>/round_XX.txt` is the guideline the classifiers received after XX
refinement rounds (0 = seed). `platform-<platform>/targets/` holds the Targets guidelines induced
from a single platform. `rounds.json` gives, for every round, whether the revision was accepted
(otherwise the previous guideline is kept), the number of posts seen so far, and the MHS
`comment_id`s of the posts shown.
