# Autoresearch run log — M8 rails harness

**Goal:** implement the 3 rails environments' reward functions until
`validate_harness.py` passes all assertions.
**Metric:** assertions passing (higher is better). **Scope:** the 3 reward
modules. **Verify:** `m5-venv/bin/python validate_harness.py | tail -1`.

| Iter | Change | Metric | Δ | Decision |
|------|--------|--------|---|----------|
| 0 | baseline — Phase 0 scaffold (stub rewards) | 46/66 | — | — |
| 1 | implement `source_status` rewards (extract_json + 3 fns) | 51/66 | +5 | keep |
| 2 | implement `schema_discipline` rewards (5 fns); fix `§`→`§` JSON-escape in citation matching | 57/66 | +6 | keep |
| 3 | implement `missing_facts` rewards (3 fns incl. over-ask guard) | 63/66 | +6 | keep |
| 4 | wire `load_environment` (SingleTurnEnv + Rubric) in all 3 envs | 66/66 | +3 | keep — **goal achieved** |

**Result:** 66/66. STRUCT 36/36 · GOLD 16/16 · ANTIHACK 1/1 · WIRING 13/13.

Metric is at its ceiling (66 = total assertion count) — loop stopped on goal
completion. One bug found and fixed by the loop (iter 2): `json.dumps`
escapes `§` to `§`, so the raw-text citation regex matched nothing;
fixed with an escape-normalizing pass.

## What 66/66 means — and does not

It means the reward functions score every hand-authored adversarial case in
`validate_harness.py` correctly, the anti-hack assertion holds (an always-ask
policy loses), and all 3 envs build as `verifiers` SingleTurnEnvs. It does
**not** mean the harness is complete or any trained model is good — the
ceiling is the quality of the oracle + seed datasets. See README.
