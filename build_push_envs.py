#!/usr/bin/env python3
"""
build_push_envs.py — assemble hub-ready environment packages into dist_envs/.

The Prime environments hub requires the importable module name to equal the
(underscored) package name, a `tags` field in pyproject, a README, and a
hatchling build-system. It also installs only the wheel — so the datasets are
embedded as a gzip+base64 blob (self-contained, like the M7 sprint env).

This reads the oracle-validated modules + datasets under `environments/`
(unchanged — `validate_harness.py` still scores those) and emits push-ready
packages under `dist_envs/`. Rebuild after any reward or data change:
    python3 build_push_envs.py
"""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVS = ROOT / "environments"
DIST = ROOT / "dist_envs"

SPECS = [
    {"src": "source_status", "pkg": "market_structure_source_status",
     "hub": "market-structure-source-status",
     "desc": ("M8 rails harness: legal-source status classification — bill "
              "vs enacted law vs proposed/final rule vs guidance vs "
              "enforcement action; never treat proposed text as binding law."),
     "tags": ["legal", "regulatory", "classification", "train", "eval"]},
    {"src": "schema_discipline", "pkg": "market_structure_schema_discipline",
     "hub": "market-structure-schema-discipline",
     "desc": ("M8 rails harness: Market Structure Impact Mapper output "
              "discipline — valid JSON, required fields, no categorical "
              "exemptions, grounded citations, proposed-bill caveat."),
     "tags": ["legal", "regulatory", "json", "format", "train", "eval"]},
    {"src": "missing_facts", "pkg": "market_structure_missing_facts",
     "hub": "market-structure-missing-facts",
     "desc": ("M8 rails harness: missing-fact detection — flag withheld "
              "facts, decline to conclude on incomplete facts, and do not "
              "over-ask when every needed fact is present."),
     "tags": ["legal", "regulatory", "calibration", "train", "eval"]},
]

OLD_LOADER = '''def _load_split(split: str) -> list[dict]:
    path = Path(__file__).parent / "data" / f"{split}.jsonl"
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows'''


def new_loader(blob: str) -> str:
    return (
        f'_EMBEDDED_DATA = "{blob}"\n\n\n'
        'def _load_split(split: str) -> list[dict]:\n'
        '    """Decode the dataset embedded at build time (self-contained)."""\n'
        '    import base64 as _b64\n'
        '    import gzip as _gz\n'
        '    raw = _gz.decompress(_b64.b64decode(_EMBEDDED_DATA))\n'
        '    return json.loads(raw).get(split, [])'
    )


PYPROJECT = '''[project]
name = "{hub}"
description = "{desc}"
tags = {tags}
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "verifiers>=0.1.5",
    "datasets>=2.0.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build]
include = ["{pkg}.py", "pyproject.toml", "README.md"]

[tool.hatch.build.targets.wheel]
include = ["{pkg}.py"]

[tool.verifiers.eval]
num_examples = 8
rollouts_per_example = 3
'''

README = '''# {hub}

{desc}

### Task
Single-turn. The model emits one JSON object; the rubric scores it with
deterministic reward functions — no LLM judge, no lawyer labels.

### Datasets
Synthetic, templated market-structure scenarios embedded in the module
(gzip+base64). Splits selected via the `split` environment argument.

### Environment Arguments
| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `split` | str | `"train"` | `train` or `eval` |
| `max_examples` | int | `-1` | cap on dataset size (-1 = all) |

### Metrics
| Metric | Meaning |
| ------ | ------- |
| `reward` | mean of the rubric's reward functions (each in [0,1]) |

Part of the M8 Market Structure Impact Mapper "rails" RFT harness.
'''


def main():
    DIST.mkdir(exist_ok=True)
    for s in SPECS:
        srcfile = ENVS / s["src"] / f'{s["src"]}.py'
        code = srcfile.read_text()
        if OLD_LOADER not in code:
            raise SystemExit(f"loader block not found in {srcfile}")
        data = {}
        for sp in ("train", "eval"):
            lines = (ENVS / s["src"] / "data" / f"{sp}.jsonl").read_text()
            data[sp] = [json.loads(ln) for ln in lines.splitlines() if ln.strip()]
        blob = base64.b64encode(
            gzip.compress(json.dumps(data).encode())).decode()
        code = code.replace(OLD_LOADER, new_loader(blob))

        outdir = DIST / s["pkg"]
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f'{s["pkg"]}.py').write_text(code)
        (outdir / "pyproject.toml").write_text(PYPROJECT.format(
            hub=s["hub"], desc=s["desc"], tags=json.dumps(s["tags"]),
            pkg=s["pkg"]))
        (outdir / "README.md").write_text(README.format(
            hub=s["hub"], desc=s["desc"]))
        print(f'built dist_envs/{s["pkg"]}  '
              f'(train={len(data["train"])} eval={len(data["eval"])} '
              f'blob={len(blob)} chars)')
    print("done.")


if __name__ == "__main__":
    main()
