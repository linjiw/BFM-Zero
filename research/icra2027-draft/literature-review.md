# Literature Review: Curriculum Learning & LLM Teachers for Behavioral Foundation Models

Compiled 2026-07-21 from a multi-agent deep-research pass (108 search/fetch/verify agents; 25
claims adversarially verified 3-0 against primary sources; key gap-papers re-verified by hand).
Prepared as the related-work substrate for an ICRA 2027 submission extending BFM-Zero.

---

## 1. Automatic curriculum learning (ACL) in RL

| Paper | Venue | ID | One-line takeaway |
|---|---|---|---|
| Teacher algorithms for CL of Deep RL (ALP-GMM), Portelas et al. | CoRL 2019 | 1910.07224 | GMM over *absolute learning progress* selects tasks in **continuous** task spaces; surrogate continuous bandit. |
| ACL for Deep RL: A Short Survey, Portelas et al. | IJCAI 2020 | 2003.04664 | Defines ACL as learned task-selection function D: H→T; taxonomy covers goals/env/initial states/rewards — **no category for curricula over a learned latent task space**. |
| PAIRED, Dennis et al. | NeurIPS 2020 | 2012.02096 | Regret (antagonist−protagonist return gap) as curriculum signal; emergent complexity. Needs a second agent to estimate regret. |
| Prioritized Level Replay, Jiang et al. | ICML 2021 | 2010.03934 | Replay tasks scored by learning potential (TD error); emergent easy→hard ordering. |
| ACCEL, Parker-Holder et al. | ICML 2022 | 2203.01302 | *Edit* high-regret levels to stay at the frontier; evolution + regret curation. |
| Skew-Fit, Pong et al. | ICML 2020 | 1903.03698 | Entropy-maximizing goal distribution in a learned latent space; provable state coverage. |
| GoalGAN (Florensa), AMIGo, asymmetric self-play | ICML'18 / ICLR'21 / ICLR'18 | 1705.06366, 2006.12122, 1703.05407 | Generator/teacher proposes goals of intermediate difficulty. |
| Reverse curriculum / RSI (DeepMimic) | CoRL'17 / SIGGRAPH'18 | 1707.05300, 1804.02717 | Initial-state curricula; reference-state initialization for motion imitation. |

**Implication for BFM-Zero.** Every one of these operates on hand-parameterized task spaces
(terrain params, level seeds, goal coordinates, start states). BFM-Zero's task space is a learned
256-d sphere where *every point is executable*. ALP-GMM's continuous-bandit view transfers
directly (with von Mises–Fisher components replacing Gaussians on the sphere); PLR transfers as
re-weighting of the existing `z_buffer`; ACCEL's "edit" operator becomes geodesic perturbation of
high-regret z's. PAIRED's regret needs no antagonist here — see §5.

## 2. Curricula in legged/humanoid robot learning

| Paper | Venue | ID | One-line takeaway |
|---|---|---|---|
| Rudin et al., Learning to Walk in Minutes | CoRL 2021 | 2109.11978 | Game-inspired terrain curriculum: per-robot promote/demote, near-zero cost at massive parallelism. Standard in legged RL. |
| ALLSTEPS, Xie et al. | SCA 2020 | 2005.04323 | Explicit ablation: adaptive curriculum is *necessary* for hardest bipedal skills. |
| PHC, Luo et al. | ICCV 2023 | 2305.06456 | Hard-negative mining over motion clips + progressive capacity; 98.9% AMASS coverage. |
| PULSE, Luo et al. | ICLR 2024 | 2310.04582 | Distills curriculum-trained PHC into a 32-d latent skill space — curriculum quality upstream determines latent coverage; **no curriculum inside the latent space**. |
| GMT | arXiv 2025 | 2506.14770 | Adaptive per-clip sampling from tracking error **on a real Unitree G1** — clip-level only. |
| AMP / ASE / CALM / MaskedMimic | SIGGRAPH'21-'24 | 2104.02180, 2205.01906, 2310.10056, 2409.14393 | Adversarial/latent skill learning lineage; MaskedMimic uses staged distillation, not automatic curricula. |

**Implication.** The field's strongest humanoid results all rely on difficulty-driven *data*
curricula (clips, terrains). BFM-Zero already has a primitive one (EMD-exponential clip
re-weighting every 9.6M steps). Nobody schedules the *latent task distribution* itself, even
though for a BFM that distribution — not the clip list — defines what the model can be prompted
to do.

## 3. LLM/VLM-guided reward & curriculum design

| Paper | Venue | ID | One-line takeaway |
|---|---|---|---|
| Eureka | ICLR 2024 | 2310.12931 | LLM writes reward code, evolutionary reflect loop; beats human rewards on 83% of 29 tasks. |
| DrEureka | RSS 2024 | 2406.01967 | LLM co-designs rewards + domain-randomization for sim-to-real. |
| Eurekaverse | CoRL 2024 | 2411.01775 | LLM writes progressively harder *environment code* (quadruped parkour); beats human curricula, real-robot transfer. |
| CurricuLLM | ICRA 2025 | 2409.18382 | LLM generates subtask sequences as reward/goal code; humanoid locomotion to hardware. |
| Text2Reward / Language-to-Rewards | ICLR'24 / CoRL'23 | 2309.11489, 2306.08647 | Language → reward code/params for online adaptation. |
| OMNI | ICLR 2024 | 2306.01711 | FM as "interestingness model" combined with learning progress to pick next tasks — closest in *spirit* (FM + LP), but discrete task sets. |
| Voyager / ELLM / Motif | 2023 | 2305.16291, 2302.06692, 2310.00166 | LLM proposes goals / shapes intrinsic reward from captions/preferences. |
| RL-VLM-F | ICML 2024 | 2402.03681 | VLM pairwise preferences as reward signal from a text task description. |

**Implication.** In *every* LLM-teacher work, the grounding interface is **code or environment
text** — the LLM's proposal must be compiled and *trained into* a policy from scratch (hours-days
per proposal, the well-known Eureka bottleneck). A BFM inverts this: BFM-Zero's
`reward_wr_inference` turns any reward function into an executable task vector z in seconds, by
relabeling 150k stored transitions **without stepping the simulator**. An LLM teacher over a BFM
can therefore propose → ground → *execute and evaluate* a task in one rollout, closing its loop
thousands of times faster than Eureka-style pipelines.

## 4. Behavioral foundation models & zero-shot RL

| Paper | Venue | ID | One-line takeaway |
|---|---|---|---|
| FB representations, Touati & Ollivier | NeurIPS 2021 | 2103.07945 | M^π_z ≈ F·B; reward → z embedding gives provably near-optimal zero-shot policies. |
| Does Zero-Shot RL Exist? | ICLR 2023 | 2209.14935 | FB best/most consistent (~85% of supervised); zero-shot quality is **highly sensitive to the training data/task distribution** — the exact lever a curriculum controls. |
| FB-CPR / Meta Motivo | ICLR 2025 | 2504.11054 | FB + latent-conditioned discriminator regularization toward mocap; the algorithm BFM-Zero adapts. |
| HILP / METRA | ICML'24 / ICLR'24 | 2402.15567, 2310.08887 | Alternative latent skill geometries (Hilbert, temporal-metric); directional latent spaces. |
| DIAYN | ICLR 2019 | 1802.06070 | Skill discovery via discriminability — no downstream task grounding. |
| BFM-Zero | arXiv Nov 2025 | 2511.04131 | FB-CPR on a real Unitree G1: shared latent space for motions/goals/rewards; **no curriculum learning anywhere in the paper**; fixed z mixture (0.2 goal / 0.6 expert / 0.2 uniform), fixed 50% expert-tracking envs, EMD-exponential clip prioritization as the only adaptive component. |

## 5. The gap — verified, and narrowed precisely

Four 2025–2026 works approach the gap without closing it (each hand-re-verified):

1. **Epistemically-Guided FB Exploration** (RLJ 2025, 2507.05477): derives *exploration policies*
   minimizing FB posterior variance during pretraining. Uncertainty machinery over FB exists at
   **train time**, but as data-collection policy design — no task-difficulty curriculum, no
   scheduling of the z distribution, no teacher, no humanoid.
2. **OpTI-BFM** (ICLR 2026, 2510.20264): UCB/optimism over task vectors — **test-time only**
   (task inference for a frozen, pretrained BFM), with linear-bandit regret bounds. Explicitly
   assumes "well-trained BFMs."
3. **Behavioral Task Sampling** (ICML 2026, 2604.25496): shows random z sampling is suboptimal;
   extracts z's from the dataset → +20% zero-shot. **Static** dataset-derived distribution fixed
   before training — not adaptive, no difficulty signal, no teacher, no LLM, no robot. This paper
   is simultaneously (a) the strongest evidence that the z-distribution lever matters and (b) the
   reason we cannot claim "first non-uniform z sampling."
4. **Text2BFM / Plan-Don't-Pose** (arXiv 2026, 2605.29906) grounds *language* into a frozen BFM's
   latent space — but via a trained variational bottleneck, for text-to-motion **generation**, not
   for training; no LLM-in-the-loop, no curriculum. (Also FB-MEBE, 2603.25464: entropy-maximizing
   behavior distributions during FB training — undirected, no difficulty/progress signal.)

**Surviving gap (the paper's claim):** *No prior work adaptively schedules the latent task
distribution of a behavioral foundation model during training — neither with model-internal
difficulty/progress/regret signals, nor with an LLM teacher that grounds semantic curriculum
goals into the latent space — and no curriculum of any kind has been demonstrated for a humanoid
BFM.* Positioning requirements: cite #1–4 above and differentiate (train-time + adaptive +
teacher + humanoid); do not claim novelty on non-uniform z sampling per se or on
uncertainty-over-z per se.

## 6. What the gap analysis implies for method design

- **The regret signal is free in FB models.** UED methods (PAIRED) pay for regret with an
  antagonist agent. In an FB model, for any z the "promised" value is F(s₀,a₀,z)·z and the
  *achieved* value is measurable from the rollout as Σ γᵗ B(sₜ)·z (the implicit reward of task z
  is r_z(s) = B(s)·z up to covariance correction). Self-consistency regret
  ẑregret(z) = F·z − Σ γᵗ B(sₜ)·z is computable per rollout with zero extra networks — a
  UED-grade curriculum signal unique to the FB family. High positive regret = the frontier
  (model believes the task is doable but the policy can't do it); near-zero = mastered or
  correctly-predicted-hard; use F-ensemble disagreement to separate those two.
- **All three of BFM-Zero's hand-set task knobs are the same knob.** Rollout z mixture, update
  z mixture / relabeling, and clip/reset priorities all shape the empirical distribution ρ(z)
  that the FB TD loss is averaged over. A single teacher score over z unifies them.
- **The LLM belongs at the slow timescale with grounded actuators.** Telemetry (per-clip EMD
  with *motion names*, loss curves, cluster summaries) → capability diagnosis → proposals emitted
  only through the model's own encoders: reward code → `reward_wr_inference` → z (seconds,
  sim-free); goal frame → B(goal) → z; clip/reset re-weighting. The backward map is the grounding
  interface between language and the policy's task space — no reward training, no env code.
- **Evaluation template exists.** ALLSTEPS-style curriculum ablations; Rudin-style parallel-sim
  setting; GMT as the clip-level-curriculum baseline on the same robot; Behavioral Task Sampling
  as the static-z baseline; BFM-Zero's own EMD-prioritization as the built-in baseline; headline
  metrics: steps-to-EMD<0.75, worst-decile clip EMD (tail coverage), zero-shot reward-task suite,
  get-up success rate.
