# Validation report: SOCRATES training-loop integration

Date: 2026-07-22 · Gate: design → implementation → **validation** · Verdict: **VALIDATION-READY**
(independent validation reviewer concurred: VALIDATION-READY with 4 conditions — all addressed, see §Conditions)

Process note: design review, repo-fidelity review, and validation review ran as
independent reviewer passes (repo-fidelity and validation delivered full
reports; design/correctness reviewers were cut off by infrastructure timeouts —
their partial findings plus a lead re-derivation of each open question are
folded in below).

## Independent validation-review highlights (beyond the lead's checks)
- Reconciled every telemetry number analytically, including a subtlety the lead
  missed: `torch.randint` samples tracking envs **with replacement**, so the
  expected distinct-tracking-env count is ~6.45 (observed exactly 6 then 7
  after rotation) — n_dropped_short deltas fit perfectly.
- Confirmed tracking-z churn does NOT contaminate the archive (1-step segments
  all short-dropped), but found a **stale-tracking-z leak**: envs leaving the
  tracking set at a rotation keep an expert tracking-z until their next refresh
  (~3-4 of window 6's segments). Kept as documented limitation (valid
  on-manifold prompts, genuine regret); filtering is a phase-2 option.
- V-2 strict same-seed float-tolerance comparison vs a pre-patch checkout was
  NOT run (code-inspection + runtime no-op evidence only) — recorded as an
  open hardening item, to run only if byte-identity is ever contested.
- Overhead re-estimated at ~4.3% of smoke step time (above the 3% design
  target, below the 10% abort bar; un-synced perf_counter — approximate).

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

## Conditions from the validation reviewer — resolution
1. **Steering-usage evidence** → CLOSED: `pool_draws_total` +
   `sampler_installed` metrics added; re-run shows 800 draws/window post-fit
   (= every z-refresh request served from the pool).
2. **Pool-collapse guard + pool_promise_median** → CLOSED: implemented
   (baseline = median promise pre-install; trip at <10% of baseline;
   `test_collapse_guard_trips_on_promise_drop` covers it) and both metrics
   logged.
3. **Stale-tracking-z leak** → documented in SocratesRunConfig docstring;
   phase-2 filtering option noted.
4. **Time-varying fake-F** → CLOSED: FakeModel gained `promise_drift`; the
   lifecycle test now fails if the promise is recomputed at close instead of
   captured at open (tail deliberately returns a different value).

## Conditions carried to the A/B phase
1. Measure overhead at 1024 envs (abort >10%; optimize R-3 syncs if needed;
   smoke-scale estimate ~4.3%).
2. Distributional steering check on the real model (fraction of rollout z's in
   frontier clusters vs uniform baseline).
3. Disagreement-gate calibration (flat on-distribution per checkpoint study —
   evaluate promise-relative u/|P| gating before the full runs).
4. Optional: strict same-seed pre-patch no-op comparison if ever contested.
