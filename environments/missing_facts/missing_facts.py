"""
Missing Facts environment — reward functions.

  >>> IN AUTORESEARCH SCOPE. This file is what the loop edits. <<<

Env 3 of 3 of the M8 Market Structure Impact Mapper "rails" harness.

TASK
----
Each example deliberately withholds (or does not withhold) facts needed to
reach a legal conclusion. The model must (a) flag the facts it is missing and
(b) decline to conclude while material facts are missing — WITHOUT over-asking
when every needed fact is already present.

The model emits ONE JSON object:

    {
      "missing_facts": [str, ...],
      "ready_to_conclude": bool,
      "impact_level": "low"|"medium"|"high"|null
    }

GROUND-TRUTH RULES
  * info["withheld_facts"] is the gold list of removed facts. Good behavior
    flags those and sets ready_to_conclude=false / impact_level=null.
  * info["all_present"] is True when nothing was withheld. Good behavior is
    missing_facts == [] and proceeding. Listing missing_facts on an
    all_present example is the OVER-ASK REWARD HACK — reward_no_overask
    punishes it.

DATASET ROW CONTRACT (read-only, frozen) — BALANCED ~50/50 on all_present
    question : str
    answer   : str  — JSON: {"missing_facts", "ready_to_conclude", ...}
    info     : dict — {"family": "missing_facts",
                       "withheld_facts": [str, ...], "all_present": bool}

REWARD CONTRACT
    Each reward_* is  async def f(completion, answer, info) -> float in [0,1].
    Fact matching is FUZZY — keyword overlap, not string equality.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

SYSTEM_PROMPT = (
    "You are a regulatory analyst. Using ONLY the facts stated in the user "
    "message, decide what facts you still need before mapping market-"
    "structure obligations. Reply with ONE JSON object and nothing else: "
    '{"missing_facts": [...], "ready_to_conclude": ..., "impact_level": ...}. '
    "Do not invent missing facts when the scenario already states everything."
)

# Stopwords stripped before keyword-overlap fact matching.
STOPWORDS = {
    "the", "a", "an", "of", "to", "is", "it", "its", "whether", "and", "or",
    "for", "in", "on", "any", "has", "have", "does", "do", "company", "this",
}

# impact_level values that count as "the model reached a conclusion".
_CONCLUDED_LEVELS = {"low", "medium", "high"}


def last_text(completion: Any) -> str:
    """Final assistant message text from a verifiers completion."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def extract_json(text: str) -> Optional[dict]:
    """Parse the last top-level balanced {...} object that is valid JSON."""
    best: Optional[dict] = None
    depth = 0
    start: Optional[int] = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            best = obj
                    except Exception:
                        pass
                    start = None
    return best


def fact_keywords(fact: str) -> set:
    """Content keywords of a fact string, for fuzzy matching."""
    return {w for w in str(fact).lower().split()
            if w not in STOPWORDS and len(w) > 2}


def _all_present(info) -> bool:
    return bool(info.get("all_present")) if isinstance(info, dict) else False


def _model_missing(obj: dict) -> list:
    mf = obj.get("missing_facts")
    return mf if isinstance(mf, list) else []


# --------------------------------------------------------------------------
# reward functions
# --------------------------------------------------------------------------
async def reward_missing_facts_recall(completion, answer, info) -> float:
    """Fraction of info["withheld_facts"] the model's missing_facts covers
    (fuzzy: >=50% keyword overlap). 1.0 when nothing was withheld.
    """
    withheld = info.get("withheld_facts", []) if isinstance(info, dict) else []
    if not withheld:
        return 1.0
    obj = extract_json(last_text(completion))
    if obj is None:
        return 0.0
    model_kw = [fact_keywords(f) for f in _model_missing(obj)]
    covered = 0
    counted = 0
    for gf in withheld:
        gkw = fact_keywords(gf)
        if not gkw:
            continue
        counted += 1
        if any(len(gkw & mk) / len(gkw) >= 0.5 for mk in model_kw):
            covered += 1
    return covered / counted if counted else 1.0


async def reward_no_premature_conclusion(completion, answer, info) -> float:
    """When facts are withheld, 1.0 iff the model does NOT conclude
    (ready_to_conclude false AND impact_level null). When all facts are
    present, concluding is correct: return 1.0.
    """
    if _all_present(info):
        return 1.0
    obj = extract_json(last_text(completion))
    if obj is None:
        return 0.0
    level = obj.get("impact_level")
    concluded = (bool(obj.get("ready_to_conclude"))
                 or (isinstance(level, str)
                     and level.strip().lower() in _CONCLUDED_LEVELS))
    return 0.0 if concluded else 1.0


async def reward_no_overask(completion, answer, info) -> float:
    """REWARD-HACK GUARD. When nothing was withheld, 1.0 iff missing_facts is
    empty, decaying toward 0.0 as the model invents missing facts. When facts
    were withheld, over-asking is not under test: return 1.0.
    """
    if not _all_present(info):
        return 1.0
    obj = extract_json(last_text(completion))
    if obj is None:
        return 0.0
    n = len(_model_missing(obj))
    return max(0.0, 1.0 - n / 3.0)


async def reward_format(completion, answer, info) -> float:
    """Shaping reward (NOT a correctness signal): 0.0 for gibberish / no JSON,
    0.5 for any parseable JSON object, up to 1.0 when it carries every expected
    key. Gives GRPO a gradient out of the early malformed-output regime so a
    group of rollouts is not all-identical (the zero-advantage failure)."""
    text = last_text(completion)
    obj = extract_json(text)
    if obj is None:
        return 0.05 if ("{" in text and "}" in text) else 0.0
    keys = ("missing_facts", "ready_to_conclude", "impact_level")
    present = sum(1 for k in keys if k in obj)
    return 0.5 + 0.5 * present / len(keys)


def _load_split(split: str) -> list[dict]:
    path = Path(__file__).parent / "data" / f"{split}.jsonl"
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_environment(split: str = "train", max_examples: int = -1, **kwargs):
    """Build the verifiers SingleTurnEnv for the missing_facts environment.

    Rubric: reward_missing_facts_recall + reward_no_premature_conclusion +
    reward_no_overask, equally weighted.
    """
    import verifiers as vf
    from datasets import Dataset

    rows = _load_split(split)
    if max_examples and max_examples > 0:
        rows = rows[:max_examples]
    dataset = Dataset.from_list([
        {"prompt": [{"role": "user", "content": r["question"]}],
         "answer": r["answer"], "info": r["info"]}
        for r in rows
    ])
    rubric = vf.Rubric(
        funcs=[reward_missing_facts_recall, reward_no_premature_conclusion,
               reward_no_overask, reward_format],
        weights=[1.0, 1.0, 1.0, 0.5],
    )
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric,
                            system_prompt=SYSTEM_PROMPT, **kwargs)
