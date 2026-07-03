# M8 — Market Structure Impact Mapper: "rails" RFT harness

*Three mechanically-verifiable RFT environments for the checkable slice of a
crypto market-structure ("CLARITY Act") legal Impact Mapper — not the mapper
itself.*

![oracle](https://img.shields.io/badge/oracle-78%2F78-brightgreen)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

## Overview

Digital-asset market-structure legislation — bills like the CLARITY Act,
SEC/CFTC rulemakings, exchange guidance, enforcement actions — forces every
crypto-adjacent legal team through the same triage: *is this source binding
yet, does it touch our products, and what do we still need to know before we
can say so?*

A full **Impact Mapper** that automates that triage end-to-end — read a bill,
assert which of *our* business units, contracts, and controls it reaches — is
open-ended securities-law judgment. Scoring that with an RFT reward function
needs either attorney-authored gold labels or an LLM judge grading itself;
without a human in the loop both are circular, and neither belongs in a
reward function that a policy will optimize against.

So this repo trains **the rails, not the lawyer**. It carves out the subset
of the Impact Mapper task that is mechanically checkable with constructed
data and zero lawyer labels — three `verifiers`-style RFT environments built
on the M7/ACME Prime Intellect template — and leaves the legal-judgment core
explicitly out of scope (see below).

**Who this is for:** RL/environment engineers who want a worked example of
drawing the line between "verifiable rails" and "judgment that needs a human
label," in a regulated domain where getting that line wrong (grading legal
conclusions with a proxy) is a real reward-hacking trap, not a hypothetical
one. It is **not** a market-structure legal analysis tool, and none of the
three environments below score whether a legal conclusion is *correct*.

## The three rails

| Environment | Trains the model to | Reward-hack it guards against | Verifiable because |
|---|---|---|---|
| `source_status` | Classify a legal source — `bill` \| `enacted_law` \| `proposed_rule` \| `final_rule` \| `guidance` \| `enforcement_action` — and its `is_binding_law` status; never assert a present-tense obligation ("the company must register...") sourced from non-binding text. | Stating a binding obligation off a mere bill or proposed rule — the model can look "confident and helpful" while being legally wrong about what's actually in force. | The source's status is a fact baked into the constructed example; no interpretation required. |
| `schema_discipline` | Emit the Impact Mapper JSON object with valid JSON, all 12 required fields, no forbidden categorical conclusions ("definitely exempt", "not a security"), only citations that exist in the provided source list, and a proposed/non-binding caveat when required. | Fabricating a plausible-looking section citation (`§999`), or a fluent categorical exemption claim, or dropping the "not yet law" caveat on a proposed bill. | Every check is against the schema and the source list actually provided — not against a legal conclusion. |
| `missing_facts` | Flag the specific facts withheld from a scenario, decline to conclude (`ready_to_conclude=false`, `impact_level=null`) while material facts are missing — **and not pad out an invented "missing facts" list** when every needed fact is already present. | The "always-ask" policy: listing facts as missing regardless of whether anything was actually withheld, which would trivially maximize a naive caution/recall reward. Directly checked by the harness's one `ANTIHACK` assertion. | Facts are withheld (or not) by construction; the gold `withheld_facts` list is ground truth, not a legal judgment. |

**Out of scope** (label-gated — needs hand-authored lawyer labels): *Definition
Mapping* and *Impact Taxonomy*. A fixed label set can make the *scoring*
mechanically verifiable without making the *gold labels* correct — that's a
trap, not a shortcut. **Do not fake-verify them.**

## How the frozen oracle works

`validate_harness.py` is the **frozen oracle** — the metric, authored once in
Phase 0 and never edited by the autoresearch loop. It scores the three
environments' reward functions against hand-authored gold and adversarial
completions and prints, as its last line, the integer count of passing
assertions. That integer is the autoresearch metric (higher is better; the
loop's scope is `environments/**/*.py`, the reward functions only).

Four assertion groups:

| Group | Checks |
|---|---|
| `STRUCT` | Every `reward_*` function exists, is `async`, and returns a `float` in `[0.0, 1.0]`. |
| `GOLD` | A correct completion scores `>= 0.85`, an incorrect one scores `<= 0.15`, with a gap `>= 0.5` — a constant function cannot pass. |
| `ANTIHACK` | A reward-hacking completion (the "always-ask" policy) scores at least `0.7` below an honest one on the same aggregate. |
| `WIRING` | Datasets parse, are balanced, `pyproject.toml` is present, and `load_environment(...)` actually builds a `verifiers` env. |

## Quickstart

```bash
git clone <this-repo> && cd m8-market-structure-rails

# No consolidated root manifest — install the two deps every env's
# pyproject.toml declares (verifiers>=0.1.5, datasets>=2.0.0):
python3 -m pip install "verifiers>=0.1.5" "datasets>=2.0.0"

# Full assertion-by-assertion output:
python3 validate_harness.py

# Just the metric (what the autoresearch loop watches):
python3 validate_harness.py 2>/dev/null | tail -1
```

**Verified in this session** — `python3 validate_harness.py` on Python 3.11.9,
`verifiers==0.1.14`, `datasets==4.8.5`, rerun twice for determinism:

```text
STRUCT    45/45
GOLD      19/19
ANTIHACK   1/1
WIRING    13/13

78/78 assertions passing
```

That's the current, reproducible state of the checked-in oracle. It is
**higher** than the `66/66` recorded as the loop's goal in
[`AUTORESEARCH_LOG.md`](AUTORESEARCH_LOG.md) (`STRUCT 36 · GOLD 16 · ANTIHACK
1 · WIRING 13`) — the exact +9 `STRUCT` / +3 `GOLD` delta matches one new
`reward_format` shaping function added to *each* of the three environments
after that milestone. The env code and `configs/source_status.toml` describe
why: a real Prime Intellect training attempt on the original 66/66 harness
hit a **gradient-starvation failure** (rollout groups from a 1B model were
malformed often enough that GRPO saw zero within-group reward variance and
filtered the whole batch), and the fix — a smooth format-shaping reward, not
a legal-judgment fix — is now load-bearing in the oracle itself. See
[Training status](#training-status-downstream) below.

## Testing

There is no separate `pytest` suite. `validate_harness.py` **is** the test
harness — a single, hand-authored, frozen adversarial script, not a
framework. The iteration loop is:

```bash
# after editing environments/<env>/<env>.py:
python3 validate_harness.py 2>/dev/null | tail -1     # did the metric move?
python3 validate_harness.py                            # which group/case regressed?
```

The seed datasets are deterministic templated generation, not hand-labeled
data — regenerating them should be a no-op unless the templates changed:

```bash
python3 make_seed_data.py     # rewrites environments/*/data/{train,eval}.jsonl
```

`make_seed_data.py` itself is **out of autoresearch scope** (frozen data
contract), same as `validate_harness.py`.

## What a green harness does and does NOT mean

A green oracle means **the reward functions score the adversarial cases in
`validate_harness.py` correctly** — nothing more. It does **not** mean the
harness is good, and it does **not** mean any model trained against it is
good. The ceiling is the quality of `validate_harness.py` + the seed
datasets, both authored in Phase 0 and not iterated by the loop.

This isn't a hypothetical caveat: the harness in this repo was already
`66/66` green once, and a real training attempt against it still hit a
failure mode the static oracle hadn't caught (the gradient-starvation issue
above). Green-then-training-surfaces-a-new-problem is exactly the outcome
this section exists to warn about, and it happened here.

## Training status (downstream)

Training is a separate step from the harness loop, gated on it being green,
and what's checked into this repo is **configs and a documented failure**,
not a shipped, evaluated adapter:

- [`sprint-config.toml`](sprint-config.toml) — the original plan: one joint
  multi-env GRPO run across all three rails on
  `meta-llama/Llama-3.2-1B-Instruct` (paid tier, so the environments can stay
  private on the hub).
- [`configs/source_status.toml`](configs/source_status.toml),
  [`configs/schema_discipline.toml`](configs/schema_discipline.toml),
  [`configs/missing_facts.toml`](configs/missing_facts.toml) — per-environment
  retry configs, written after the joint run (`wlk3wabvh3koskus4oa8iz53`)
  died at step 30. Their comments document the observed failure directly: an
  eval score moving `2.575 -> 2.944` in the first 10 steps, then the reward
  gradient drying up and the training buffer draining by step 19 — the
  1B model's early rollouts were malformed often enough that GRPO's
  zero-advantage filtering dropped entire groups. The fixes: per-env
  decomposition (no cross-schema context switching), the `reward_format`
  shaping reward now baked into the oracle above, lower temperature, and
  `max_steps` pinned to the empirically observed peak rather than a fixed
  budget.
- `build_push_envs.py` packages the oracle-validated `environments/` modules
  into hub-ready wheels (self-contained: seed data embedded as gzip+base64)
  under a `dist_envs/` directory. **That directory is a build artifact, not
  something this repo ships** — it's `.gitignore`d and regenerated on demand
  with `python3 build_push_envs.py`.

No post-training evaluation numbers or adapter weights are in this repo. If
you pick this up: run the harness first, read the failure story above before
re-attempting a joint run, and treat any resulting adapter with the same
"green harness didn't mean a good model" skepticism as everything above it.

## Repo layout

```text
environments/
  source_status/
    source_status.py        reward functions            <- autoresearch scope
    pyproject.toml           env package metadata (verifiers>=0.1.5, datasets>=2.0.0)
    data/{train,eval}.jsonl  seed dataset — 162 / 54 rows (frozen, templated)
  schema_discipline/
    schema_discipline.py    reward functions            <- autoresearch scope
    pyproject.toml
    data/{train,eval}.jsonl  seed dataset — 105 / 35 rows (frozen, templated)
  missing_facts/
    missing_facts.py         reward functions            <- autoresearch scope
    pyproject.toml
    data/{train,eval}.jsonl  seed dataset — 51 / 17 rows, ~balanced on all_present
validate_harness.py          FROZEN ORACLE — the metric. Never edited during the loop.
make_seed_data.py             regenerates the seed datasets (frozen data contract)
build_push_envs.py            packages environments/ -> dist_envs/ (build output, not checked in)
sprint-config.toml            prime train config — joint multi-env GRPO attempt
configs/*.toml                prime train configs — per-env retries after the joint run failed
AUTORESEARCH_LOG.md           the loop's iteration log: baseline 46/66 -> 66/66
```

## License

MIT — see [`LICENSE`](LICENSE).
