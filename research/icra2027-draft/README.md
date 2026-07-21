# ICRA 2027 draft: SOCRATES — curriculum + LLM teacher over BFM-Zero's latent task space

Contents:
- `main.tex` — full paper draft (IEEEtran; compiles on Overleaf; experiment numbers are placeholders/protocol)
- `literature-review.md` — verified literature review (25 claims checked 3-0 against primary sources; gap papers re-verified by hand)
- this file — why this idea, alternatives considered, implementation map to the repo

## Why this idea won (over alternatives considered)

Candidate directions evaluated against: novelty (survives the 2025-26 gap check), ICRA fit
(robots + hardware story), leverage of what BFM-Zero uniquely provides, and feasibility on the
released pipeline.

1. **Curriculum over the latent task space z with a self-referential regret signal + LLM
   semantic teacher (CHOSEN).**
   - Novelty verified: no prior adaptive train-time curriculum over a BFM/FB latent task space
     (nearest misses: epistemic FB *exploration* RLJ'25; OpTI-BFM = *test-time* UCB over z,
     ICLR'26; Behavioral Task Sampling = *static* non-uniform z, ICML'26; Text2BFM = language→z
     for *generation*, not training). Gap statement in the draft is worded to survive all four.
   - Unique leverage: the FB factorization gives a UED-grade regret signal (promise F·z vs
     realization Σγᵗ B(sₜ)·z) *for free, per rollout, no antagonist* — an observation not in any
     paper found. This is the technical core and the most defensible contribution.
   - LLM angle is economically inverted vs Eureka-line work: grounding costs seconds
     (reward→z via buffer relabeling, no sim), so LLM-in-the-loop *pretraining* becomes feasible.
   - ICRA fit: G1 hardware story inherited from BFM-Zero; curriculum lineage (Rudin, ALLSTEPS,
     GMT) is core ICRA literature.

2. LLM-designed reward functions for BFM-Zero fine-tuning (Eureka-for-G1). Rejected: direct
   collision with Eureka/DrEureka/CurricuLLM; doesn't use the BFM's structure; incremental.
3. Curriculum over domain randomization / physics (ACCEL/DrEureka style). Rejected: crowded
   space, orthogonal to the BFM contribution, weaker novelty.
4. Test-time task inference improvements. Rejected: OpTI-BFM (ICLR'26) occupies this.
5. Distillation/architecture directions (MoE over z, PULSE-style compression). Rejected:
   engineering-flavored, no curriculum/teacher story, weaker fit to the prompt.

Decision: (1), with (2)'s mechanism absorbed as the slow teacher's actuator.

## Key technical claims to validate early (de-risking order)

1. **Regret signal sanity** (1-2 days, offline): on a trained checkpoint, compute
   promise−realization across z types (expert-encoded, uniform, reward-prompt z's). Expect:
   correlates with per-clip EMD where z = clip encoding; near-zero for mastered clips.
   If this fails, the paper core fails — test first. Hooks: `F`, `B`, buffers, and eval
   rollouts all exposed; ~200 LoC script.
2. **vMF teacher in the loop** (1-2 weeks): replace z_buffer sampling with φ-weighted vMF
   mixture; 96M-step runs vs B1/B2 baselines on the smoke-scaled config first.
3. **LLM actuator round-trip** (days): reward snippet → `reward_wr_inference` → z → one rollout
   → score. Entire loop already exists in `reward_inference.py`; needs an API-callable wrapper.

## Repo touch points

- Rollout z source: `FBAgent.maybe_update_rollout_context` (agents/fb/agent.py:354-378) — swap
  z_buffer.sample for teacher.sample; expert-tracking share currently hardcoded 0.5 there too.
- Update mixture/relabeling: `FBcprAgent.sample_mixed_z` (agents/fb_cpr/agent.py:126-150),
  `relabel_ratio` (config).
- Clip priorities: `update_sampling_weight_by_id` (utils/motion_lib/motion_lib_base.py:140-170)
  + expert buffer `update_priorities` — already plumbed from eval, reuse for teacher.
- Reset frames: `_resample_motion_time_and_ids` (envs/legged_robot_motions.py:161-171) — needs a
  small patch to accept a per-clip time distribution (currently uniform).
- Reward→z grounding: `FBModel.reward_wr_inference` (agents/fb/model.py:134-150) + the
  relabeling worker pool in envs/g1_env_helper/bench/reward_eval_hv.py.
- Telemetry: per-clip EMD csv (evaluations), train_log.txt metrics; add per-rollout
  regret/disagreement logging (cheap inner products) in the training loop.

## Naming

SOCRATES = Self-referential Open-ended Curriculum via Regret And TElemetry Steering.
(The teacher that only asks questions the student almost can answer.)
