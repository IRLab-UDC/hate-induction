"""Settings, prompts, example formatting and quality checks for guideline induction."""

import csv
import difflib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

# Annotation context conditions: the information shown to the guideline writer for each post.
CONDITIONS = {
    "majority_label": [],
    "votes": ["votes"],
    "votes_targets": ["votes", "targets"],
    "votes_targets_demographics_explicit": ["votes", "targets", "demographics"],
}
# Induction pools, as a suffix of the setting name: "" = disagreement posts (default),
# "_random" = all posts, "_consensus" = unanimous posts.
POOL_SUFFIXES = {"": "disagreement", "_random": "random", "_consensus": "consensus"}
PLATFORMS = ("reddit", "twitter", "youtube")

SETTINGS = {c + s: f for c, f in CONDITIONS.items() for s in POOL_SUFFIXES}
# Targets induced from the disagreement posts of a single platform.
SETTINGS.update({f"votes_targets_src_{p}": CONDITIONS["votes_targets"] for p in PLATFORMS})


def pool_of(setting):
    return next((pool for suffix, pool in POOL_SUFFIXES.items() if suffix and setting.endswith(suffix)),
                "disagreement")


def platform_of_setting(setting):
    return setting.rsplit("_src_", 1)[1] if "_src_" in setting else None


def is_explicit_demographics(setting):
    return setting.startswith("votes_targets_demographics_explicit") and pool_of(setting) != "consensus"


def has_disagreement_sections(setting):
    return "votes" in SETTINGS[setting] and pool_of(setting) != "consensus"


VOTE_LABELS = {0: "Not Hate Speech", 1: "Unclear", 2: "Hate Speech"}
GOLD_LABELS = {0: "Not Hate Speech", 1: "Hate Speech"}
TARGET_FIELDS = ["race", "religion", "origin", "gender", "sexuality", "age", "disability"]
DEMOGRAPHIC_FIELDS = ["gender", "trans", "age", "race", "religion", "sexuality", "education", "income", "ideology"]

# ============================================================
# PROMPTS
# ============================================================

DEFINITION = (
    "Hate speech is defined as language characterised by offensive, "
    "derogatory, humiliating, or insulting discourse that promotes "
    "violence, discrimination, or hostility towards individuals or "
    "groups based on attributes such as race, religion, ethnicity, "
    "or gender."
)

SYSTEM_PROMPT = (
    "You are an expert at empirical qualitative analysis. Your task is to induce "
    "specific, granular classification rules strictly from the provided dataset. "
    "Do not restate the general definition of hate speech. Instead, identify distinct "
    "linguistic patterns, tropes, or rhetorical tactics present in the data. "
    "Maximize the variety of distinct patterns identified. Every rule must be "
    "grounded in a specific, exact quote from the examples."
)

GUIDELINE_FORMAT = """Generate guidelines in this exact format:
CORE QUESTION: [one yes/no question capturing the central classification distinction]

HATE SPEECH IF the post exhibits any of these distinct patterns:
- [Specific tactic/trope 1, e.g., dehumanizing comparisons] -- quote: "[exact phrase copied from an example]"
- [Specific tactic/trope 2, e.g., targeted sexual violence] -- quote: "[exact phrase copied from an example]"
- [Generate 8 to 15 distinct criteria, capturing the full variety of the provided examples. Each must have a unique quote.]

NOT HATE SPEECH IF the post exhibits:
- [Specific pattern 1, e.g., generic profanity without a target group] -- quote: "[exact phrase copied from an example]"
- [Specific pattern 2, e.g., attacking concepts or institutions rather than people] -- quote: "[exact phrase copied from an example]"
- [Generate 5 to 10 distinct criteria, capturing the full variety of the provided negative examples. Each must have a unique quote.]

KEY VOCABULARY / CUES: [words or short phrases that literally appear in the examples above -- copy them verbatim, do not generate generic hate-speech vocabulary that isn't actually present in the examples]

TRICKY CASES: [Identify 3 to 5 distinct edge cases. For each, quote at least one specific example and explain the precise linguistic or contextual ambiguity.]"""

DISAGREEMENT_FORMAT = GUIDELINE_FORMAT + """

ANNOTATOR DISAGREEMENT PATTERNS: [Select 4 to 6 distinct examples where annotators disagreed. For each: quote the post, report the exact vote split shown, and state an analytical hypothesis for why annotators likely disagreed, focusing on differing interpretations of intent, target, or severity based on the specific text.]"""

DEMOGRAPHIC_FORMAT = GUIDELINE_FORMAT + """

ANNOTATOR DISAGREEMENT PATTERNS: [Select 4 to 6 distinct examples where annotators disagreed. For each: quote the post, report the exact vote split shown, and say which annotator groups labelled it Hate Speech and which did not, naming the characteristics that differ between the two sides (e.g., "Hate Speech: 2 women, both liberal; Not Hate Speech: 2 men, one conservative"). Then explain the split BY THOSE CHARACTERISTICS: which characteristic (e.g., gender, political ideology, race, religion, sexuality, age, or belonging to the targeted group) separates the two sides, and what in the specific text those annotators likely responded to. Do not explain a split only by generic "differing interpretations of the post's intent".]

GROUP-DEPENDENT CASES: [Identify 2 to 4 kinds of posts on which annotator groups split systematically in the examples. For each: describe the kind of post, quote at least one example, state which annotator groups labelled such posts Hate Speech and which did not, and name the textual cue that distinguishes these posts. Describe the split only; do not say whose judgement is correct.]"""

GROUNDING_WARNING = """
IMPORTANT: 
1. Do not write generic criteria (e.g., "uses offensive language"). Criteria must name the specific mechanism of offense (e.g., "uses historical slurs regarding ethnicity").
2. Every criterion, vocabulary term, and tricky case above must be traceable to something that literally appears in the examples below. 
3. Ensure the criteria reflect the full breadth of the provided dataset."""

REFINE_INTRO = (
    "Below are the CURRENT classification guidelines for determining if a post is HATE SPEECH, "
    "followed by NEW examples that were not used to write them. Revise the guidelines so they "
    "also account for the new examples."
)

REFINE_INSTRUCTIONS = """REFINEMENT RULES:
1. Keep every existing criterion that the new examples do not contradict. Keep its original quote.
2. Add new criteria for patterns in the new examples that the current guidelines do not cover yet, each with an exact quote from a new example.
3. If a new example contradicts a criterion (e.g., a post matching a HATE SPEECH criterion is labelled Not Hate Speech), narrow, rewrite or move that criterion and explain the change as a TRICKY CASE.
4. Stay within the count limits of the format: at most 15 HATE SPEECH criteria and at most 10 NOT HATE SPEECH criteria, each listed once. Before adding a criterion beyond these limits, merge overlapping criteria or drop the least-supported ones. The revised guidelines should be about as long as the current ones, not longer.
5. Quotes may come from the current guidelines or from the new examples, but never invent them.
6. Output ONLY the complete revised guidelines in the exact format below. Do not describe what you changed."""

DEMOGRAPHIC_REFINE_RULE = """
7. In ANNOTATOR DISAGREEMENT PATTERNS, keep the group splits already described unless the new examples contradict them, and add splits between annotator groups that the new examples show and the section does not cover yet. Every entry must explain its split by the annotator characteristics that differ between the two sides, not only by generic "differing interpretations of the post's intent". If you would exceed 6 entries, replace the least informative ones.
8. In GROUP-DEPENDENT CASES, keep the kinds of posts already described unless the new examples contradict them; add kinds of posts on which the new examples show annotator groups splitting; keep 2 to 4 entries, each with a quote, the groups on each side and the distinguishing textual cue."""

CONSOLIDATE_PROMPT = """The classification guidelines below have too many criteria: {n_hate} HATE SPEECH criteria and {n_not} NOT HATE SPEECH criteria. Condense them to at most {max_hate} HATE SPEECH criteria and at most {max_not} NOT HATE SPEECH criteria.

RULES:
1. Merge criteria that describe the same or overlapping patterns into one; drop the least specific ones if merging is not enough.
2. Every criterion you keep must keep one of the quotes it had, copied exactly. Do not write new quotes.
3. Copy every other section (CORE QUESTION, KEY VOCABULARY / CUES, TRICKY CASES{extra_sections}) exactly as it is.
4. Output ONLY the complete condensed guidelines, in the same format. Do not describe what you changed.

GUIDELINES:
{guideline}"""

LEGEND = {
    "majority_label": "Output is the aggregate label assigned to the post by its annotators.",
    "votes": (
        "Output lists every annotator's own answer to \"Is this post hate speech?\": "
        "Hate Speech, Unclear, or Not Hate Speech."
    ),
    "targets": "Target group(s) are the identity groups the annotators judged the post to be about.",
    "demographics": "Each annotator is described by their self-reported demographics.",
}


def guideline_format(setting):
    if not has_disagreement_sections(setting):
        return GUIDELINE_FORMAT
    return DEMOGRAPHIC_FORMAT if is_explicit_demographics(setting) else DISAGREEMENT_FORMAT


def format_legend(setting):
    keys = SETTINGS[setting] or ["majority_label"]
    return "EXAMPLE FORMAT:\n" + "\n".join(f"- {LEGEND[k]}" for k in keys)


def build_seed_prompt(setting, examples_block):
    return f"""Analyze these examples to create classification guidelines for determining if a post is HATE SPEECH.
Definition: {DEFINITION}

{format_legend(setting)}

{examples_block}
{GROUNDING_WARNING}

{guideline_format(setting)}"""


def build_refine_prompt(setting, current_guideline, examples_block):
    rule = DEMOGRAPHIC_REFINE_RULE if is_explicit_demographics(setting) else ""
    return f"""{REFINE_INTRO}
Definition: {DEFINITION}

CURRENT GUIDELINES:
{current_guideline}

{format_legend(setting)}

NEW EXAMPLES:
{examples_block}
{GROUNDING_WARNING}

{REFINE_INSTRUCTIONS}{rule}

{guideline_format(setting)}"""


def build_consolidate_prompt(setting, guideline, max_hate, max_not_hate):
    stats = guideline_stats(guideline)
    extra = ", ANNOTATOR DISAGREEMENT PATTERNS" if has_disagreement_sections(setting) else ""
    if is_explicit_demographics(setting):
        extra += ", GROUP-DEPENDENT CASES"
    return CONSOLIDATE_PROMPT.format(n_hate=stats["n_hate_criteria"], n_not=stats["n_not_hate_criteria"],
                                     max_hate=max_hate, max_not=max_not_hate,
                                     extra_sections=extra, guideline=guideline)


def build_messages(user_prompt):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


# ============================================================
# EXAMPLES
# ============================================================

def clean_value(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    value = str(value).strip()
    return value if value and value.lower() not in {"nan", "none", "null"} else None


def format_targets(row):
    targets = [f"{f}={v}" for f in TARGET_FIELDS if (v := clean_value(row.get(f"target_{f}")))]
    return ", ".join(targets) if targets else "none flagged"


def format_annotator(row, idx):
    demo = []
    for field in DEMOGRAPHIC_FIELDS:
        values = row.get(f"annotator_{field}_list") or []
        if idx < len(values) and (value := clean_value(values[idx])):
            demo.append(f"{field}={value}")
    return ", ".join(demo) if demo else "no demographics available"


def format_example(row, setting):
    features = SETTINGS[setting]
    lines = [f'Input: "{row["text"]}"']
    if "targets" in features:
        lines.append(f"Target group(s): {format_targets(row)}")
    if "votes" not in features:
        lines.append(f"Output: {GOLD_LABELS[int(row['gold_label'])]}")
        return "\n".join(lines) + "\n"
    votes = [VOTE_LABELS[int(v)] for v in row["individual_labels"]]
    if "demographics" not in features:
        lines.append(f"Output (individual annotator judgments): {', '.join(votes)}")
    else:
        lines.append("Output (individual annotator judgments):")
        lines += [f"  Annotator {i + 1} ({format_annotator(row, i)}): {v}" for i, v in enumerate(votes)]
    return "\n".join(lines) + "\n"


def format_examples(setting, rows):
    return "\n".join(format_example(r, setting) for r in rows)


# ============================================================
# QUALITY CHECKS
# ============================================================

MAX_HATE_CRITERIA = 20      # hard caps; the prompt asks for at most 15 / 10
MAX_NOT_HATE_CRITERIA = 12
MAX_GROWTH = 1.5            # a revision may not exceed 1.5x the length of the guideline it revises
TEMPLATE_ECHOES = ["[Specific tactic", "[Specific pattern", "[Generate ", "[Select ", "[Identify ", "[one yes/no"]
BULLET = re.compile(r"^\s*(-|\d+[.)])\s+")
QUOTE = re.compile(r'quote:\s*["“]([^"”]+)["”]', re.IGNORECASE)
CRITERIA_SECTION = re.compile(r"^\s*(NOT HATE SPEECH IF|HATE SPEECH IF)\b", re.IGNORECASE)
OTHER_SECTION = re.compile(r"^\s*(KEY VOCABULARY|TRICKY CASES|ANNOTATOR DISAGREEMENT|GROUP-DEPENDENT|CORE QUESTION)",
                           re.IGNORECASE)
CRITERION = re.compile(r'^\s*(?:[-*•]|\d+[.)])\s*(.*?)\s*--\s*quote:\s*["“](.*)["”]\s*$', re.IGNORECASE)
CRITERION_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
QUOTE_KEYWORD = re.compile(r"\bquotes?\b", re.IGNORECASE)
QUOTED = re.compile(r'["“]([^"”]+)["”]')
ELLIPSIS = re.compile(r"\s*(?:\.\.\.+|…|\[\s*\.\.\.\s*\]|\[…\])\s*")
WORD = re.compile(r"[a-z0-9@#]+(?:'[a-z]+)?")
NEAR_THRESHOLD = 0.9        # word-level similarity accepted as a quote with minor edits
MIN_QUOTE_WORDS = 3         # shorter quotes must match exactly
# Words that show a disagreement explanation uses annotator characteristics (Demographics).
GROUP_TERMS = re.compile(
    r"\b(wom[ae]n|m[ae]n|male|female|gender|non-?binary|trans\w*|liberal\w*|conservative\w*|ideolog\w*|"
    r"politic\w*|partisan|white|black|asian|latin[xoa]?|hispanic|middle[- ]eastern|native|pacific|"
    r"christian\w*|jewish|jews?|muslim\w*|religio\w*|atheist\w*|secular|straight|heterosexual|gay|lesbian\w*|"
    r"bisexual\w*|lgbt?q?\w*|sexual(ity| orientation)|older|younger|age[ds]?|generation\w*|educat\w*|income|"
    r"in-?group|out-?group|member\w*|demographic\w*|identit\w*)\b", re.IGNORECASE)


def _section_lines(text, start, end):
    upper = text.upper()
    i = upper.find(start)
    if i < 0:
        return []
    j = upper.find(end, i + len(start))
    body = text[i + len(start): j if j >= 0 else len(text)]
    return [l.strip() for l in body.split("\n") if BULLET.match(l)]


def guideline_stats(text):
    return {
        "n_hate_criteria": len(_section_lines(text, "HATE SPEECH IF", "NOT HATE SPEECH IF")),
        "n_not_hate_criteria": len(_section_lines(text, "NOT HATE SPEECH IF", "KEY VOCABULARY")),
        "n_chars": len(text),
    }


def quotes(text):
    return {" ".join(q.lower().split()) for q in QUOTE.findall(text)}


def invented_quotes(text, *sources):
    """Quotes in `text` that appear in none of `sources`."""
    return quotes(text) - set().union(*(quotes(s) for s in sources))


def criteria(guideline):
    """(side, criterion, quote) for every item of the two criteria sections (quote None if absent)."""
    out, side = [], None
    for line in guideline.splitlines():
        m = CRITERIA_SECTION.match(line)
        if m:
            side = "not_hate" if m.group(1).upper().startswith("NOT") else "hate"
            continue
        if OTHER_SECTION.match(line):
            side = None
            continue
        if not side or not CRITERION_ITEM.match(line):
            continue
        c = CRITERION.match(line)
        if c:
            out.append((side, c.group(1).strip(), c.group(2).strip()))
            continue
        k = QUOTE_KEYWORD.search(line)
        q = QUOTED.search(line, k.end()) if k else None
        crit = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line[:k.start()] if k else line).rstrip(" -,:;")
        out.append((side, crit, q.group(1).strip() if q else None))
    return out


def norm_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return " ".join(text.lower().split())


def quote_fragments(quote):
    """The normalised quote split at ellipses into fragments that must appear in order."""
    out = []
    for piece in re.split(r'"\s*(?:and|,)\s*"', norm_text(quote)):
        frags = [f.strip(" .,;:!?\"'") for f in ELLIPSIS.split(piece)]
        if any(frags):
            out.append([f for f in frags if f])
    return out


def _in_order(frags, text):
    pos = 0
    for f in frags:
        i = text.find(f, pos)
        if i < 0:
            return False
        pos = i + len(f)
    return True


def quote_words(text):
    return WORD.findall(norm_text(text))


def near_ratio(qw, tw):
    """Best word-level similarity between the quote and any equally long window of the post."""
    n = len(qw)
    if not n or not tw:
        return 0.0
    return max(difflib.SequenceMatcher(None, qw, tw[i:i + n], autojunk=False).ratio()
               for i in range(max(len(tw) - n + 1, 1)))


class PostIndex:
    """The posts shown to the writer, {comment_id: text}, for locating quotes."""

    def __init__(self, posts):
        self.text = dict(posts)
        self.norm = {cid: norm_text(t) for cid, t in self.text.items()}
        self.words = {cid: quote_words(t) for cid, t in self.text.items()}

    def found(self, quote):
        if any(quote in t for t in self.text.values()):
            return True
        pieces = quote_fragments(quote)
        if pieces and any(all(_in_order(p, t) for p in pieces) for t in self.norm.values()):
            return True
        qw = quote_words(quote)
        return (len(qw) >= MIN_QUOTE_WORDS and bool(self.text)
                and max(near_ratio(qw, w) for w in self.words.values()) >= NEAR_THRESHOLD)


def quote_pieces(quote):
    """The separate quotes of a criterion that cites several ('a" and "b')."""
    return [q.strip().strip('"') for q in re.split(r'"\s*(?:and|,)\s*"', quote) if q.strip().strip('"')]


def ungrounded_criteria(text, posts):
    """Criteria whose quote is missing or not found in `posts` (a PostIndex)."""
    return [c for c in criteria(text)
            if c[2] is None or not quote_pieces(c[2]) or not all(posts.found(q) for q in quote_pieces(c[2]))]


def required_sections(setting):
    sections = ["CORE QUESTION", "HATE SPEECH IF", "NOT HATE SPEECH IF", "KEY VOCABULARY", "TRICKY CASES"]
    if has_disagreement_sections(setting):
        sections.append("ANNOTATOR DISAGREEMENT PATTERNS")
    if is_explicit_demographics(setting):
        sections.append("GROUP-DEPENDENT CASES")
    return sections


def generic_disagreement_entries(text):
    """(n generic, n entries) in ANNOTATOR DISAGREEMENT PATTERNS; an entry is generic when its
    explanation names no annotator characteristic."""
    upper = text.upper()
    i = upper.find("ANNOTATOR DISAGREEMENT PATTERNS")
    if i < 0:
        return 0, 0
    j = upper.find("GROUP-DEPENDENT CASES", i)
    entries = [BULLET.sub("", l) for l in text[i: j if j >= 0 else len(text)].split("\n") if BULLET.match(l)]
    n_generic = 0
    for entry in entries:
        k = entry.rfind("Speech:")
        rest = entry[k:] if k >= 0 else entry
        dot = rest.find(". ")
        n_generic += not GROUP_TERMS.search(rest[dot + 2:] if dot >= 0 else rest)
    return n_generic, len(entries)


def guideline_problems(setting, text, truncated=False, previous=None, posts=None):
    """Reasons a generated guideline is rejected; empty if it passes. `previous` is the guideline
    it revises; `posts` (a PostIndex of every post shown so far) enables the quote check."""
    problems = []
    if truncated:
        problems.append("hit max_tokens")
    missing = [s for s in required_sections(setting) if s not in text.upper()]
    if missing:
        problems.append(f"missing sections: {missing}")
    if any(echo in text for echo in TEMPLATE_ECHOES):
        problems.append("echoes the format template")
    stats = guideline_stats(text)
    if stats["n_hate_criteria"] > MAX_HATE_CRITERIA:
        problems.append(f"{stats['n_hate_criteria']} HATE SPEECH criteria (max {MAX_HATE_CRITERIA})")
    if stats["n_not_hate_criteria"] > MAX_NOT_HATE_CRITERIA:
        problems.append(f"{stats['n_not_hate_criteria']} NOT HATE SPEECH criteria (max {MAX_NOT_HATE_CRITERIA})")
    if previous and len(text) > MAX_GROWTH * len(previous):
        problems.append(f"grew {len(text) / len(previous):.1f}x (max {MAX_GROWTH}x)")
    bullets = [BULLET.sub("", l).lower() for l in text.split("\n") if BULLET.match(l)]
    if len(bullets) > len(set(bullets)):
        problems.append(f"{len(bullets) - len(set(bullets))} repeated lines")
    if is_explicit_demographics(setting):
        n_generic, n_entries = generic_disagreement_entries(text)
        if n_entries and n_generic > n_entries / 2:
            problems.append(f"{n_generic} of {n_entries} disagreement explanations name no annotator characteristic")
    if posts is not None and (bad := ungrounded_criteria(text, posts)):
        problems.append(f"{len(bad)} criteria quote no post shown")
    return problems


# ============================================================
# DATA AND MODEL
# ============================================================

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_platforms(path=None):
    """{comment_id: platform} from the MHS `platform` column."""
    codes = {0: "reddit", 1: "reference", 2: "twitter", 3: "youtube"}
    with open(path or DATA / "MHS_full_cols.csv", newline="", encoding="utf-8") as f:
        return {int(r["comment_id"]): codes.get(int(float(r["platform"])), "unknown") for r in csv.DictReader(f)}


def load_pool(path, settings):
    """The induction pool of `settings`, sorted by comment_id. All settings must share one pool."""
    pools = {(pool_of(s), platform_of_setting(s)) for s in settings}
    if len(pools) != 1:
        raise ValueError(f"Settings from different pools must be induced separately: {settings}")
    pool, platform = pools.pop()
    keep = {"disagreement": lambda r: r["is_disagreement"] is True,
            "consensus": lambda r: len(set(r["individual_labels"])) == 1,
            "random": lambda r: True}[pool]
    rows = sorted((r for r in read_jsonl(path) if keep(r)), key=lambda r: r["comment_id"])
    if platform:
        platforms = load_platforms()
        rows = [r for r in rows if platforms.get(r["comment_id"]) == platform]
    return rows


def shuffled(rows, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


def load_llm(model, max_model_len=None):
    from vllm import LLM
    return LLM(model=model, **({"max_model_len": max_model_len} if max_model_len else {}))


def generate(llm, prompts, max_tokens, temperature=0.2, seed=None):
    """Completions of a batch of chat prompts, and whether each one hit max_tokens."""
    from vllm import SamplingParams
    params = SamplingParams(temperature=temperature, top_p=0.9, max_tokens=max_tokens, seed=seed)
    outputs = llm.chat(prompts, sampling_params=params, chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text.strip() for o in outputs], [o.outputs[0].finish_reason == "length" for o in outputs]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
