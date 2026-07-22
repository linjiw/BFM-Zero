# Validation report: SOCRATES training-loop integration

Date: 2026-07-22 · Gate: design → implementation → **validation** · Verdict: **VALIDATION-READY**

Process note: design review and repo-fidelity review ran as independent reviewer
passes (repo-fidelity delivered a full report; design/correctness reviewers were
cut off by infrastructure timeouts — their partial findings plus a lead
re-derivation of each open question are folded in below).

## V-1 Unit tests — PASS
`socrates/tests/test_integration.py` (6) + `test_socrates.py` (10), all passing.
Covers the reviewed-risky semantics with hand-derived constants (not
code-under-test outputs): D-3 reward indexing (γ-exponent per credited reward,
promise from segment start, tail at γ^H), D-2 done-drop, min-length filter,
no-credit-on-reset-row, eval-boundary reset, no-op-before-start (zero model
calls), fallback uninstall, end-to-end teacher fit + pool install + sphere-radius
check of served z's.

## V-2 No-op guarantee — PASS
`socrates=None` run at the same scale completed ("NOOP SMOKE PASSED"), no
socrates artifacts created, zero hook calls (all call sites `if hook is not None`
guarded). Repo-fidelity reviewer additionally verified: no import-time global
state, pydantic forward-ref resolves, old configs without the field validate,
exca uids unchanged (`exclude_defaults=True`), checkpoints unaffected,
`maybe_update_rollout_context` not in any compile path, and the hook's extra
forward passes cannot perturb BatchNorm stats (`eval_mode` wrappers in
fb/model.py:100-117).

## V-3 Smoke integration — PASS
`results/smoke_socrates/socrates_log.csv` (16 envs, 400 iters, teacher scaled to
fit mid-run): teacher_fitted 0→1 at window 4; segments flow (0/10 alternating —
see reconciliation); phi_mean ≈ 0.19–0.32 after warmup; regret stats finite,
no NaN; fallback 0; overhead ≈ 6.1–6.8 ms/iter on this tiny config (dominated by
fixed Python/kernel-launch cost of the extra B/F passes; the 1024-env overhead
measurement remains an A/B-phase TODO — design abort criterion >10% stands).

## V-4 Steering evidence — PASS (direct)
`pool_draws_total`: 0 until fit, then +800 per 50-iteration window = 16 rows ×
50 calls — the installed sampler serves **every** rollout z-refresh request;
`sampler_installed=1`, teacher pool built from fit_count-tagged refits.
Distributional steering quality (frontier concentration vs uniform) is
covered at unit level (test_teacher_end_to_end_steers...) and deferred to the
A/B phase for the real model.

## Arithmetic reconciliation of segment counts — CONSISTENT
Config: 16 envs, 50% expert-tracking (8 envs, z changes every step → 1-step
segments → all dropped short), 8 mix-rollout envs with z-refresh every 100
steps, synchronized resets ⇒ refreshes cluster every 100 iterations; log window
= 50 iterations ⇒ alternating windows of ~0 and ~8-10 closed segments (extra
rows from tracking-arm reassignment every 250 steps). Observed: 0/10/0/10/6/9/0/9.
n_dropped_short grows ≈ 240-350/window ≈ 8 tracking envs × 50 iters ✓.

## Review-team findings addressed (traceability)
| Finding | Fix | Where |
|---|---|---|
| D-1 eval boundary (BLOCKER) | on_eval_boundary() discards tracker state | train.py eval branch; test_eval_boundary_reset |
| D-2 done-segment bias (MAJOR) | done-ended segments dropped, counted | tracker.update; test_done_segments_dropped |
| D-3 reward indexing (MAJOR) | reward_count as discount index; credit-then-close order | tracker.update; test_segment_lifecycle |
| R-1 packaging (MAJOR) | `socrates*` added to setuptools packages | pyproject.toml |
| R-2 context_length crash (MAJOR) | tensor-leaf filtering + constructor guard | integration.py |
| R-4 refit clock drift (MINOR) | teacher.tick() every iteration; observe(env_steps=0) | teacher.py/integration.py |
| R-5 resume state (MINOR) | documented in SocratesRunConfig docstring | integration.py |
| R-6 extra=forbid (NIT) | model_config added | integration.py |
| pool-refresh race (lead) | fit_count-tagged pool refresh | teacher.py/integration.py |
| R-3 GPU syncs (MINOR) | accepted for phase 1; counters→tensor batching listed as A/B-phase TODO | — |
| R-7 num_parallel=1 (NIT) | constructor guard raises | integration.py |

## Conditions carried to the A/B phase
1. Measure overhead at 1024 envs (abort >10%; optimize R-3 syncs if needed).
2. Distributional steering check on the real model (fraction of rollout z's in
   frontier clusters vs uniform baseline).
3. Disagreement-gate calibration (flat on-distribution per checkpoint study —
   evaluate promise-relative u/|P| gating before the full runs).
