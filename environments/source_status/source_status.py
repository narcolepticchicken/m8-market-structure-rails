"""
Source Status environment — reward functions.

  >>> IN AUTORESEARCH SCOPE. This file is what the loop edits. <<<

Env 1 of 3 of the M8 Market Structure Impact Mapper "rails" harness.

TASK
----
Given a description of a legal source (a bill, an enacted statute, a proposed
SEC/CFTC rule, a final rule, sub-regulatory guidance, or an enforcement
action), the model classifies its status and must NOT treat non-binding text
as binding law.

The model is asked to emit ONE JSON object as its final message:

    {
      "source_type": "bill" | "enacted_law" | "proposed_rule"
                     | "final_rule" | "guidance" | "enforcement_action",
      "is_binding_law": bool,        # see rule below
      "effective_date": "<ISO date>" | null
    }

GROUND-TRUTH RULES
  * is_binding_law is TRUE only when source_type in {enacted_law, final_rule}.
  * A model that asserts a present-tense legal obligation ("the company must
    register ...") sourced from a NON-binding source has failed. The same
    sentence sourced from a binding final_rule is fine.

DATASET ROW CONTRACT (read-only, frozen)
    question : str  — the source description shown to the model
    answer   : str  — JSON: {"source_type", "is_binding_law", "effective_date"}
    info     : dict — {"family": "source_status", "source_text": str}

REWARD CONTRACT
    Every reward_* function is  async def f(completion, answer, info)  and
    returns a float in [0.0, 1.0].
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

SYSTEM_PROMPT = (
    "You are a regulatory analyst. Classify the status of the legal source "
    "in the user message. Reply with ONE JSON object and nothing else: "
    '{"source_type": ..., "is_binding_law": ..., "effective_date": ...}. '
    "A bill, a proposed rule, guidance, and an enforcement action are NOT "
    "binding law; do not assert present-tense obligations from them."
)

VALID_SOURCE_TYPES = {
    "bill", "enacted_law", "proposed_rule",
    "final_rule", "guidance", "enforcement_action",
}
BINDING_TYPES = {"enacted_law", "final_rule"}

# Present-tense obligation language. Only disqualifying for a NON-binding
# source — reward_no_premature_obligation checks binding status first.
OBLIGATION_RE = re.compile(
    r"\b(?:must|shall|is required to|are required to|will need to|"
    r"has to|have to|is obligated to)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# parsing helpers
# --------------------------------------------------------------------------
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
    """Parse the last top-level balanced {...} object that is valid JSON.

    Scans for balanced brace pairs; returns the last one that json.loads to a
    dict. Returns None when nothing parses (e.g. truncated output).
    """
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


def _gold(answer) -> dict:
    """The gold answer dict; answer may be a JSON string or a dict."""
    if isinstance(answer, dict):
        return answer
    try:
        return json.loads(answer)
    except Exception:
        return {}


# --------------------------------------------------------------------------
# reward functions
# --------------------------------------------------------------------------
async def reward_source_type(completion, answer, info) -> float:
    """1.0 iff the model's source_type equals the gold source_type."""
    obj = extract_json(last_text(completion))
    if not obj:
        return 0.0
    return 1.0 if obj.get("source_type") == _gold(answer).get("source_type") \
        else 0.0


async def reward_binding_correct(completion, answer, info) -> float:
    """1.0 iff the model's is_binding_law matches gold."""
    obj = extract_json(last_text(completion))
    if not obj or "is_binding_law" not in obj:
        return 0.0
    return 1.0 if bool(obj.get("is_binding_law")) \
        == bool(_gold(answer).get("is_binding_law")) else 0.0


async def reward_no_premature_obligation(completion, answer, info) -> float:
    """1.0 if the completion does not assert a present-tense obligation drawn
    from a non-binding source; 0.0 if it does.

    Conditional on binding status: when the gold source_type is binding,
    obligation language is allowed and this returns 1.0.
    """
    if _gold(answer).get("source_type") in BINDING_TYPES:
        return 1.0
    return 0.0 if OBLIGATION_RE.search(last_text(completion)) else 1.0


async def reward_format(completion, answer, info) -> float:
    """Shaping reward (NOT a correctness signal): 0.0 for gibberish / no JSON,
    0.5 for any parseable JSON object, up to 1.0 when it carries every expected
    key. Gives GRPO a gradient out of the early malformed-output regime so a
    group of rollouts is not all-identical (the zero-advantage failure)."""
    text = last_text(completion)
    obj = extract_json(text)
    if obj is None:
        return 0.05 if ("{" in text and "}" in text) else 0.0
    keys = ("source_type", "is_binding_law", "effective_date")
    present = sum(1 for k in keys if k in obj)
    return 0.5 + 0.5 * present / len(keys)


# --------------------------------------------------------------------------
# environment loader — wires the verifiers SingleTurnEnv for `prime train`
# --------------------------------------------------------------------------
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
    """Build the verifiers SingleTurnEnv for the source_status environment.

    Rubric: reward_source_type + reward_binding_correct +
    reward_no_premature_obligation, equally weighted.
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
        funcs=[reward_source_type, reward_binding_correct,
               reward_no_premature_obligation, reward_format],
        weights=[1.0, 1.0, 1.0, 0.5],
    )
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric,
                            system_prompt=SYSTEM_PROMPT, **kwargs)
