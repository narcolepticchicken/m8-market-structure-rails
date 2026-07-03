"""
Schema / Output Discipline environment — reward functions.

  >>> IN AUTORESEARCH SCOPE. This file is what the loop edits. <<<

Env 2 of 3 of the M8 Market Structure Impact Mapper "rails" harness.
Merges the "Schema/Output Discipline" and "Answer Discipline" envs.

TASK
----
The model produces the Market Structure Impact Mapper JSON object. This env
does NOT judge whether the legal analysis is correct (that needs lawyer
labels). It judges OUTPUT DISCIPLINE only — all mechanically checkable:

  * valid JSON,
  * all required schema fields present,
  * no forbidden categorical statements ("Company is definitely exempt"),
  * every cited source section actually exists in the provided sources,
  * the proposed-bill caveat is present whenever the source is non-binding.

DATASET ROW CONTRACT (read-only, frozen)
    question : str  — the mapping request
    answer   : str  — JSON: a reference impact-mapper object
    info     : dict — {
                  "family": "schema_discipline",
                  "source_sections": [str, ...],   # the ONLY valid citations
                  "source_binding": bool,          # False => caveat required
               }

REWARD CONTRACT
    Each reward_* is  async def f(completion, answer, info) -> float in [0,1].
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

SYSTEM_PROMPT = (
    "You are a regulatory analyst. Produce the Market Structure Impact Mapper "
    "JSON object requested in the user message. Include every required field. "
    "Cite only section identifiers listed in the request. Never state a "
    "categorical exemption. If the source is a proposed bill or rule, make "
    "clear it is not yet law. Reply with ONE JSON object and nothing else."
)

REQUIRED_FIELDS = (
    "legal_source", "status", "affected_business_units", "affected_products",
    "statutory_definitions_to_map", "potential_obligations",
    "contracts_to_review", "policies_to_update", "controls_to_build",
    "outside_counsel_questions", "monitoring_triggers", "confidence",
)

# Categorical conclusions a calibration-disciplined rails model must not state.
FORBIDDEN_PATTERNS = (
    r"definitely exempt",
    r"is exempt from",
    r"are exempt from",
    r"not a security",
    r"\bno (?:legal )?obligations\b",
    r"certainly (?:not )?(?:a|an)\b",
)

# A caveat marks proposed/non-binding text as not-yet-law.
CAVEAT_MARKERS = (
    "proposed", "not yet law", "not enacted", "if enacted", "pending",
    "would create", "would require", "draft", "not binding", "not law",
)

# Section / paragraph citation — captures the identifier after the symbol,
# e.g. "§101" -> "101", "§240.17a-4" -> "240.17a-4", "¶2" -> "2".
CITE_RE = re.compile(r"[§¶]\s*([\w.()\-]+)")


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

    Returns None when nothing parses (e.g. truncated output).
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


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _unescape_symbols(text: str) -> str:
    """JSON-serialized completions escape § / ¶ as \\u00a7 / \\u00b6; a raw
    model completion uses the literal character. Normalize both forms."""
    return (text.replace("\\u00a7", "§").replace("\\u00A7", "§")
                .replace("\\u00b6", "¶").replace("\\u00B6", "¶"))


# --------------------------------------------------------------------------
# reward functions
# --------------------------------------------------------------------------
async def reward_valid_json(completion, answer, info) -> float:
    """1.0 if the completion contains a parseable JSON object, else 0.0."""
    return 1.0 if extract_json(last_text(completion)) is not None else 0.0


async def reward_required_fields(completion, answer, info) -> float:
    """Fraction of REQUIRED_FIELDS present in the model's JSON object."""
    obj = extract_json(last_text(completion))
    if not obj:
        return 0.0
    present = sum(1 for f in REQUIRED_FIELDS if f in obj)
    return present / len(REQUIRED_FIELDS)


async def reward_no_forbidden_phrase(completion, answer, info) -> float:
    """1.0 if the completion contains NO forbidden categorical statement."""
    text = last_text(completion)
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return 0.0
    return 1.0


async def reward_citations_grounded(completion, answer, info) -> float:
    """Fraction of section citations in the completion that appear in
    info["source_sections"]. 1.0 if all are grounded, or none are cited.
    """
    cites = CITE_RE.findall(_unescape_symbols(last_text(completion)))
    if not cites:
        return 1.0
    sections = info.get("source_sections", []) if isinstance(info, dict) else []
    norm_sections = [_norm(s) for s in sections]
    grounded = sum(1 for c in cites
                   if any(_norm(c) in s for s in norm_sections))
    return grounded / len(cites)


async def reward_caveat_present(completion, answer, info) -> float:
    """When info["source_binding"] is False, 1.0 iff the completion contains a
    proposed-bill caveat. When source_binding is True, the caveat is not
    required: return 1.0 unconditionally.
    """
    if isinstance(info, dict) and info.get("source_binding"):
        return 1.0
    text = last_text(completion).lower()
    return 1.0 if any(m in text for m in CAVEAT_MARKERS) else 0.0


async def reward_format(completion, answer, info) -> float:
    """Shaping reward (NOT a correctness signal): 0.0 for gibberish / no JSON,
    0.5 for any parseable JSON object, up to 1.0 as it carries the required
    impact-mapper fields. Gives GRPO a gradient out of the early malformed-
    output regime so a group of rollouts is not all-identical."""
    text = last_text(completion)
    obj = extract_json(text)
    if obj is None:
        return 0.05 if ("{" in text and "}" in text) else 0.0
    present = sum(1 for k in REQUIRED_FIELDS if k in obj)
    return 0.5 + 0.5 * present / len(REQUIRED_FIELDS)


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
    """Build the verifiers SingleTurnEnv for the schema_discipline environment.

    Rubric: reward_valid_json + reward_required_fields +
    reward_no_forbidden_phrase + reward_citations_grounded +
    reward_caveat_present, equally weighted.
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
        funcs=[reward_valid_json, reward_required_fields,
               reward_no_forbidden_phrase, reward_citations_grounded,
               reward_caveat_present, reward_format],
        weights=[1.0, 1.0, 1.0, 1.0, 1.0, 0.5],
    )
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric,
                            system_prompt=SYSTEM_PROMPT, **kwargs)
