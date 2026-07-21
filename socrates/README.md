# socrates/ — core algorithm for the SOCRATES curriculum framework

Implementation of the method in `research/icra2027-draft/` (main.tex + theory.tex):
curriculum learning over the latent task sphere of a forward-backward BFM.

## Modules

| Module | What it implements | Theory ref (theory.tex) |
|---|---|---|
| `regret.py` | Self-consistency regret: promise `F(s0,a0,z)·z` vs realized `Σ γᵗ B(s_{t+1})·z` (+ bootstrap tail), ensemble disagreement, streaming `RegretEstimator` for the training loop, empirical Σ_B⁻¹ | Def. 2 (promise/realization/regret), Prop. 1 (estimator), Prop. 2 (decomposition) |
| `vmf.py` | von Mises–Fisher mixtures on S^{d-1}: log-space normalizer (stable at d=256), Banerjee κ-MLE, weighted soft-EM, Wood rejection sampler | Prop. 4 (vMF-EM = tilted moment projection) |
| `teacher.py` | `FastTeacher`: frontier score φ(z) = σ(regret/τ_r)·exp(−u/τ_u)·σ(d/τ_d) with auto-scaled temperatures, score archive, periodic vMF refit, actuators (rollout z sampling with uniform floor, expert-window priorities, adaptive relabel mixture) | Eq. (3) frontier score, §teacher |
| `llm_teacher.py` | `LLMTeacher`: telemetry report builder, reward-snippet sandbox, grounding via `model.reward_wr_inference` (sim-free), validate→pool loop | §LLM teacher |

## Tests

`tests/test_socrates.py` — 10 tests, all passing (2026-07-21):
- vMF sampler moments vs analytic A_d(κ); κ-MLE roundtrip at d=256; density integrates to 1;
  EM recovers separated components; weighted EM follows the weights.
- Regret: exactly zero for a perfect FB model on a synthetic world (cyclic chain where
  F is the analytic successor sum); strictly positive for a broken policy; done-masking,
  covariance correction, disagreement properties.
- Teacher end-to-end: steers ≥75% of sampled prompts into a synthetic high-regret
  hemisphere; disagreement gate suppresses φ where the ensemble disagrees.

Run: `uv run python socrates/tests/test_socrates.py`

## Empirical validation on the official checkpoint

See `research/icra2027-draft/validate_regret*.py` (+ results CSVs). Headline:
over-promise vs per-clip tracking EMD on the released 211M-step checkpoint:
Spearman **+0.744** (p=3.9e-8, n=40). The signal the teacher needs exists in the
released model. Caveat from the same study: use the *uncorrected* realization
(B·z); the empirical Σ_B on this checkpoint has eigenvalues 0.035–5.5 and inverting
it amplifies noise (theory.tex "Practical form" note).

## Wiring into the BFM-Zero training loop (next step)

- `FBAgent.maybe_update_rollout_context` (agents/fb/agent.py:354): replace
  `z_buffer.sample` / `sample_z` with `teacher.sample_rollout_z`; keep expert-tracking
  arm, weight clips by `teacher.window_priorities(B-encoded windows)`.
- Training loop (train.py:396-423): a `RegretEstimator.begin/step/finish` cycle per
  z-refresh segment (F call at segment starts only; B(next_obs) is available from the
  update path or one extra small-MLP pass); `teacher.observe(...)` on finish.
- `FBcprAgent.sample_mixed_z` (agents/fb_cpr/agent.py:126): draw mixture weights from
  `teacher.relabel_mixture()`, add a "frontier" arm sampling `teacher.mix`.
- Slow loop: after each tracking eval, `LLMTeacher.build_report(eval_df)` → propose →
  `ground(...)` on a buffer sample → validation rollout → `pool_zs()` merged into the
  rollout prompt pool with decaying weight.
