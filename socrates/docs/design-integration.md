# Design: SOCRATES fast-teacher integration into the BFM-Zero training loop

Status: APPROVED-WITH-CHANGES (design review 2026-07-22, findings D-1..D-5
below incorporated) · Author: team lead

## 0. Design review findings (verified against code)

**D-1 (BLOCKER, fixed in §3.2): eval boundary corrupts tracker state.**
Evidence: train.py:340-348 — after an eval, `td` is re-reset and
`terminated/truncated/done` are **zeroed**, so at the next hook call
`done_prev=False` while `obs` is post-reset and all z's refresh
(`step_count=0`). The z-change path would then close every segment with a
bootstrap tail computed at the *post-reset* obs under the old z, and add one
bogus reward `B(post_reset_obs)·z_old`. Fix: `hook.on_eval_boundary()` called
in the eval branch of train.py — discards all active segments (no emission).
Also covers the pre-eval force-truncation at train.py:427-432.

**D-2 (MAJOR, fixed in §2/C-4 and §3.1): done-ended segments are not rare and
are biased — drop them.** Episodes end only by 500-step timeout
(truncation), so ~1 in 5 segments ends at an episode boundary (100-step
refresh); a timeout is not a value-zero event, so closing without tail
overstates regret systematically for those rows. Decision: done-ended
segments are **discarded** for teacher scoring (counted in telemetry as
`n_dropped_done`), mirroring the replay buffer's own `indexes = ~done` skip
(train.py:456-458). The estimator keeps only refresh-boundary segments,
which all get proper tails (theory.tex Prop. 1 applies cleanly).

**D-3 (MAJOR, fixed in §3.1): reward-accumulation semantics.** At hook time,
`obs` is the *next* state of the previous transition (train.py:397 converts
`td` which was `new_td` of the prior step). So the hook adds
`B(obs_t)·z_cur` as the reward of the *previous* step — the discount
exponent is the count of rewards already added, and the promise F(s0,a0,z)
must be captured at segment start *before* any reward is added. Segment
bookkeeping specified accordingly (reward_count as the discount index).

**D-4 (MINOR, fixed in §3.2): discriminator gate deferred.** Computing
per-segment discriminator scores needs an extra `D(obs, z)` pass per step
(FBcprModel._discriminator). Phase 1 runs φ without the plausibility gate
(`disc_score=None`, already supported by `FastTeacher.frontier_score`).

**D-5 (MINOR, fixed in §3.1): API reconciliation.** `RolloutRegret.horizon`
typed `int` but vectorized segments have per-row lengths → field widened to
`int | torch.Tensor`. `RegretEstimator` (uniform-boundary batches) is not
reusable for staggered per-env segments — `VectorRegretTracker` is a separate
class, sharing only `ensemble_promise`. Teacher pool is rebuilt on refit via
one CPU→GPU copy (~8192×256 floats, negligible at refit cadence).

Checkpoint/resume: tracker state is intentionally not checkpointed — on
resume all segments restart (same as after an eval); teacher archive refills
within ~1 refit period. Acceptable (documented limitation).

## 1. Scope (this phase)

IN: (a) vectorized per-env self-consistency-regret telemetry during training;
(b) teacher-steered rollout prompts (replacing `z_buffer.sample` when the vMF
mixture is fitted); (c) CSV/console logging of regret/frontier metrics;
(d) flag-guarded config — **`socrates=None` must be a byte-identical no-op**.

OUT (phase 2, documented but not built now): adaptive relabel mixture in
`sample_mixed_z`; expert-window priorities layered on the EMD prioritization;
LLM-teacher loop wiring; reset-frame curriculum.

Rationale: smallest reviewable diff that closes the loop
(measure regret → fit teacher → steer prompts) and can be A/B'd against
baseline B1 in a smoke run.

## 2. Constraints discovered from the code (drive the design)

C-1 `maybe_update_rollout_context` (fb/agent.py:354) is called **every env
step**; it samples a full new_z batch each call and `where`-masks it in.
Teacher sampling must therefore be O(1) per call → pre-generated GPU pool.

C-2 Per-env z refreshes are **staggered** (`step_count % 100 == 0`, and
`step_count` resets to 0 on episode reset). Expert-tracking envs (50%) get a
**new z every step**. → Segment tracking must be per-env, vectorized, and must
auto-detect z changes by comparison, not by trusting a schedule; 1-step
"segments" from tracking envs are dropped by a min-length filter. This avoids
any coupling to `env_idx_with_expert_rollout` internals.

C-3 The promise needs (s0, a0) where a0 is the action **actually taken** under
the new z — available only *after* `agent.act`. → single hook point per loop
iteration, placed after obs conversion + context update + action computation
(train.py:396-423), operating on the already-converted GPU obs dict.

C-4 On done, the next obs visible to the loop is the **post-reset** state
(vector-env autoreset; the replay buffer drops those transitions the same
way, train.py:456-458). → the final true next-state of a terminating segment
is unobservable: finish done-segments **without** the last reward term and
**without** bootstrap tail; flag them `bootstrapped=False`. Accepted bias:
one step of reward + tail on terminated segments (rare: episodes only time
out at 500 steps; z-refresh at 100 ends most segments first).

C-5 Bootstrap tail at a z-refresh needs `F(s_H, a_H(z_old), z_old)` but the
executed action at s_H belongs to z_new. → compute `a_old = actor(s_H, z_old)`
for just the refreshed rows (subset call), then `F(s_H, a_old, z_old)`.
Matches Def. 2 in theory.tex (tail is the policy's own action under z).

C-6 `model.backward_map` / `forward_map` / `actor` already wrap obs
normalization (eval-mode) + autocast + no_grad (fb/model.py:100-117) → hook
calls them directly on raw obs dicts; no normalizer handling in the hook.

C-7 Σ_B on the released checkpoint is far from identity → use **uncorrected**
realization B·z (validated choice; theory.tex "Practical form").

C-8 During seed steps actions are random → regret meaningless. Tracker starts
at `num_seed_steps` (configurable offset).

C-9 `sample_mixed_z` is `torch.compile(fullgraph=True)` — phase-2 changes to
it risk graph breaks; another reason relabel-mixture is out of scope now.

## 3. Components

### 3.1 `socrates/integration.py::VectorRegretTracker`
Per-env segment state on GPU tensors `[E]` / `[E, d]`:
`z_cur, promise, disagree, acc, seg_len, alive_mask, active_mask`.

`update(obs_t, z_t, action_t, done_prev) -> finished segments (dict of tensors)`
executed once per loop iteration:
1. `B_t = model.backward_map(obs_t)` — one pass, [E, d] (B is a 1-hidden-layer
   MLP; ~1M FLOPs/env — negligible next to Isaac physics).
2. reward accumulation: `acc += γ^seg_len · (B_t · z_cur)` for rows with
   `active & ~done_prev` (includes rows about to switch: their last reward
   belongs to the old segment).
3. `switched = active & (‖z_t − z_cur‖ > τ) & ~done_prev`;
   `ended = active & done_prev`.
4. tails for `switched` rows (subset): `a_old = model.act(obs_t[rows], z_cur[rows],
   mean=True)`; `tail = mean_k F_k(obs_t, a_old, z_cur)·z_cur`;
   `realized = acc + γ^seg_len · tail`.
5. emit finished rows with `seg_len ≥ min_len` (default 50) as a
   `RolloutRegret`-shaped batch; `ended` rows emit without tail.
6. start new segments for `switched | ended | ~active` rows:
   `promise, disagree = ensemble_promise(F(obs_t, action_t, z_t), z_t)` (subset).

Cost model @1024 envs: 1 full B pass/step; F/actor subset passes only at
refresh boundaries (amortized ~10 envs/step + a 512-row burst every 100 steps
when tracking rollouts rotate). Target overhead < 3% step time (measured in
validation phase; abort criterion if > 10%).

### 3.2 `socrates/integration.py::SocratesHook`
Owns `FastTeacher`, the tracker, a **GPU z-pool** (default 8192 rows), and a
CSV logger (`socrates_log.csv` in work_dir).

- `on_loop_iteration(obs, z, action, done_prev, t)`: tracker update → buffer
  finished segments → every `observe_every` segments call
  `teacher.observe(...)`; on teacher refit, regenerate the z-pool:
  `pool = teacher.sample_rollout_z(pool_size)` (CPU vMF → one H2D copy per
  refit, ~100k steps apart).
- `sample_z(n) -> [n, d]` GPU: random rows of the pool. Installed on the agent
  (see 3.3) only when `teacher._fitted`; before that, agent behavior unchanged.
- Safety guard: if the fraction of non-finite promises/realizeds in a window
  exceeds 1%, or the teacher pool's mean promise is < 10% of the recent
  on-distribution median (collapse indicator), uninstall the sampler, log
  `socrates/fallback=1`, continue training on the default path.

### 3.3 Patch: `fb/agent.py::maybe_update_rollout_context` (3 lines)
```python
if getattr(self, "external_z_sampler", None) is not None:
    new_z = self.external_z_sampler(z.shape[0])
elif self.cfg.train.use_mix_rollout and not self.z_buffer.empty():
    new_z = self.z_buffer.sample(...)   # existing
```
`external_z_sampler` unset ⇒ exact existing behavior. Expert-tracking arm is
untouched (tracking_z schedules still overwrite their env rows).

### 3.4 Patch: `train.py`
- `TrainConfig.socrates: SocratesRunConfig | None = None` (pydantic model in
  `socrates/integration.py`; fields: `enabled`, `frontier: FrontierConfig`
  fields inlined, `min_seg_len`, `observe_every`, `pool_size`,
  `start_after_steps` (default = num_seed_steps), `steer_rollouts: bool`).
- In `train_online`: construct hook after buffers; call
  `hook.on_loop_iteration(obs, context, action, done, t)` right after the
  action block (one call site); merge `hook.metrics()` into the periodic log.
- `if cfg.socrates is None`: no hook object, no calls — no-op guarantee.

### 3.5 Runner: `train_smoke_socrates.py`
Copy of train_smoke config + `socrates=SocratesRunConfig(...)` scaled down
(refit_every=2k steps, min_seg_len=20, pool 1024) for the validation gate.

## 4. Metrics logged (per log cadence)
`socrates/n_segments, regret_median, regret_iqr, disagree_median,
phi_mean, teacher_fitted, pool_promise_median, fallback, overhead_ms_per_step`.

## 5. Test plan (validation gate)
V-1 Unit: tracker vs a scripted 3-env sequence with staggered refreshes,
a done, and a tracking env (1-step z churn) — exact expected segments.
V-2 No-op guarantee: `socrates=None` smoke run reproduces baseline metrics
(same seed) to float tolerance; assert zero extra model calls (call counter).
V-3 Smoke integration: SOCRATES-enabled smoke run — teacher fits, pool
installs, sampled z's appear in rollouts, no NaN, overhead measured.
V-4 Steering sanity: after fit, fraction of rollout z's near frontier
clusters > uniform baseline (cosine to mixture means).

## 6. Risks / open items
- Disagreement gate flat on-distribution (checkpoint study) → φ runs on
  regret+plausibility until promise-relative gating investigated (phase 2).
- vMF fit CPU cost at refit (~65k×256 EM): run in the eval gap or subsample
  archive to 16k rows; must not block the step loop > 200 ms (measure).
- Isaac obs dict device: loop converts obs via tree_map to agent.device
  each iteration — hook reuses that dict; assert device once at init.
