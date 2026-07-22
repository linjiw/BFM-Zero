"""Training-loop integration: vectorized regret tracking + teacher steering.

See docs/design-integration.md (APPROVED-WITH-CHANGES, findings D-1..D-5).

Call protocol, once per training-loop iteration, AFTER the action block
(train.py — obs is the GPU obs dict of the CURRENT step, z the context used
this step, action the action about to be executed, done_prev the loop's
`done` array from the previous transition):

    hook.on_loop_iteration(obs=obs, z=context, action=action_t, done_prev=done, t=t)

and in the eval branch (train.py:340-348), before training resumes:

    hook.on_eval_boundary()

Semantics (D-3): at hook time obs_t is the next state of the previous
transition, so the hook first credits B(obs_t)·z_prev to the still-open
segments, then closes segments whose z changed (with a bootstrap tail at
obs_t under z_prev), drops segments whose episode ended (D-2), and opens new
segments (promise at (obs_t, action_t, z_t)).
"""

from __future__ import annotations

import csv
import time
import typing as tp
from pathlib import Path

import numpy as np
import pydantic
import torch

from .regret import RolloutRegret, ensemble_promise
from .teacher import FastTeacher, FrontierConfig


class SocratesRunConfig(pydantic.BaseModel):
    """Config surface exposed on TrainConfig.socrates (None = feature off).

    Not checkpointed: on resume, the teacher archive/fit/pool and any tripped
    safety fallback reset; steering resumes once the archive refills (~1 refit
    period). Envs with `context_length` set (nested history obs) are not
    supported — the hook refuses to construct (review finding R-2).

    Known limitation (validation review): at expert-tracking rotations (every
    rollout_expert_trajectories_length steps), envs LEAVING the tracking set
    keep their last expert tracking-z until their next %update_z_every_step
    refresh, so the archive contains some segments whose prompt is an expert
    backward-embedding rather than a pool/uniform draw. These are valid
    on-manifold prompts with genuine regret (same family as relabel z's), so
    they are kept; filtering by tracking membership is a phase-2 option.
    """

    model_config = pydantic.ConfigDict(extra="forbid")  # match repo BaseConfig

    enabled: bool = True
    # frontier / teacher
    n_components: int = 16
    archive_size: int = 65536
    refit_every_env_steps: int = 100_000
    uniform_floor: float = 0.2
    kappa_max: float = 500.0
    seed: int = 0
    # tracker
    min_seg_len: int = 50
    z_change_tol: float = 1e-4
    start_after_steps: int | None = None  # default: num_seed_steps (set by caller)
    # steering
    steer_rollouts: bool = True
    pool_size: int = 8192
    # safety
    fallback_nonfinite_frac: float = 0.01
    # logging
    log_filename: str = "socrates_log.csv"


class VectorRegretTracker:
    """Per-env staggered segment tracking on GPU (design §3.1, D-2/D-3/D-5)."""

    def __init__(self, model, num_envs: int, gamma: float, cfg: SocratesRunConfig):
        self.model = model
        self.cfg = cfg
        self.gamma = gamma
        d = model.cfg.archi.z_dim
        dev = model.device
        self.E, self.d, self.dev = num_envs, d, dev
        self.z_cur = torch.zeros(num_envs, d, device=dev)
        self.promise = torch.zeros(num_envs, device=dev)
        self.disagree = torch.zeros(num_envs, device=dev)
        self.acc = torch.zeros(num_envs, device=dev)
        self.reward_count = torch.zeros(num_envs, device=dev)  # discount index (D-3)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.n_dropped_done = 0
        self.n_dropped_short = 0

    @staticmethod
    def _tensor_leaves(obs: tp.Dict[str, torch.Tensor]) -> tp.Dict[str, torch.Tensor]:
        """Drop nested non-tensor entries (e.g. the 'history' dict when
        context_length is set — unsupported, guarded at hook construction)."""
        return {k: v for k, v in obs.items() if isinstance(v, torch.Tensor)}

    @torch.no_grad()
    def _open(self, rows: torch.Tensor, obs, z: torch.Tensor, action: torch.Tensor) -> None:
        """Start segments at rows: promise/disagreement at (obs, action, z)."""
        sub = {k: v[rows] for k, v in self._tensor_leaves(obs).items()}
        F_out = self.model.forward_map(sub, z[rows], action[rows]).float()
        p, u = ensemble_promise(F_out, z[rows].float())
        self.z_cur[rows] = z[rows]
        self.promise[rows] = p
        self.disagree[rows] = u
        self.acc[rows] = 0.0
        self.reward_count[rows] = 0.0
        self.active[rows] = True

    @torch.no_grad()
    def update(
        self,
        obs: tp.Dict[str, torch.Tensor],
        z: torch.Tensor,
        action: torch.Tensor,
        done_prev: torch.Tensor,
    ) -> tp.Tuple[RolloutRegret, torch.Tensor] | None:
        """One loop iteration. Returns (finished segments, their z's) or None.

        Only refresh-boundary segments are emitted (done-ended are dropped, D-2);
        the returned z tensor holds each finished segment's prompt (the z the
        segment was executed under), aligned row-wise with the RolloutRegret.
        """
        z = z.to(self.dev)
        done_prev = done_prev.to(self.dev)
        obs = self._tensor_leaves(obs)

        B_t = self.model.backward_map(obs).float()  # [E, d] — one full pass (C-6)

        # 1) credit previous step's reward to open segments not broken by reset
        credit = self.active & ~done_prev
        if credit.any():
            r = (B_t * self.z_cur).sum(-1)
            self.acc = torch.where(
                credit, self.acc + (self.gamma ** self.reward_count) * r, self.acc
            )
            self.reward_count = torch.where(credit, self.reward_count + 1, self.reward_count)

        # 2) classify
        z_changed = (z - self.z_cur).norm(dim=-1) > self.cfg.z_change_tol
        ended = self.active & done_prev                      # D-2: drop
        switched = self.active & ~done_prev & z_changed      # close with tail

        out = None
        if ended.any():
            self.n_dropped_done += int(ended.sum())
            self.active = self.active & ~ended

        if switched.any():
            rows = switched.nonzero(as_tuple=True)[0]
            long_enough = self.reward_count[rows] >= self.cfg.min_seg_len
            keep = rows[long_enough]
            self.n_dropped_short += int((~long_enough).sum())
            if len(keep) > 0:
                sub = {k: v[keep] for k, v in obs.items()}
                z_old = self.z_cur[keep]
                # tail action under the OLD z (C-5)
                a_old = self.model.act(sub, z_old, mean=True)
                if isinstance(a_old, np.ndarray):
                    a_old = torch.as_tensor(a_old, device=self.dev)
                F_tail = self.model.forward_map(sub, z_old, a_old).float()
                tail, _ = ensemble_promise(F_tail, z_old.float())
                realized = self.acc[keep] + (self.gamma ** self.reward_count[keep]) * tail
                out = (
                    RolloutRegret(
                        promise=self.promise[keep].clone(),
                        realized=realized,
                        regret=self.promise[keep] - realized,
                        disagreement=self.disagree[keep].clone(),
                        horizon=self.reward_count[keep].clone(),
                        bootstrapped=True,
                    ),
                    z_old.clone(),
                )
            self.active = self.active & ~switched

        # 3) (re)open segments where needed
        reopen = ~self.active
        if reopen.any():
            self._open(reopen.nonzero(as_tuple=True)[0], obs, z, action)
        return out

    def reset(self) -> None:
        """Discard all open segments (eval boundary / resume; D-1)."""
        self.active.zero_()


class SocratesHook:
    """Owns teacher + tracker + z-pool + logging (design §3.2)."""

    def __init__(
        self,
        model,
        agent,
        num_envs: int,
        gamma: float,
        cfg: SocratesRunConfig,
        work_dir: str | Path,
        start_after_steps: int,
    ):
        self.cfg = cfg
        self.agent = agent
        self.model = model
        if getattr(getattr(model.cfg.archi, "f", None), "num_parallel", 2) < 2:
            raise ValueError("SOCRATES needs an F-ensemble (num_parallel >= 2) for disagreement")
        if getattr(agent, "_model", None) is not None and hasattr(agent._model, "_context_encoder"):
            raise ValueError("SOCRATES does not support context-encoder (history-context) models yet")
        self.start_after = (
            cfg.start_after_steps if cfg.start_after_steps is not None else start_after_steps
        )
        fcfg = FrontierConfig(
            d=model.cfg.archi.z_dim,
            n_components=cfg.n_components,
            archive_size=cfg.archive_size,
            refit_every=cfg.refit_every_env_steps,
            uniform_floor=cfg.uniform_floor,
            kappa_max=cfg.kappa_max,
            seed=cfg.seed,
        )
        self.teacher = FastTeacher(fcfg)
        self.tracker = VectorRegretTracker(model, num_envs, gamma, cfg)
        self.num_envs = num_envs
        self._pool: torch.Tensor | None = None  # GPU prompt pool
        self._pool_fit_count = -1  # teacher.fit_count the pool was built from
        self._pool_draws = 0       # cumulative rows served via external sampler
        self._installed = False
        # collapse guard (design §3.2): median promise of segments closed while
        # steering, vs the pre-install on-distribution baseline
        self._promise_baseline: float | None = None
        self._recent_promises: list[float] = []
        self._fallback = False
        self._pending_z: list[torch.Tensor] = []
        self._pending_rr: list[RolloutRegret] = []
        self._window = dict(n_segments=0, n_nonfinite=0, phi_sum=0.0, overhead_ms=0.0, n_iters=0)
        self._log_path = Path(work_dir) / cfg.log_filename
        self._log_fields = None

    # ---------- z sampling (installed on the agent) ----------
    def _sample_pool(self, n: int) -> torch.Tensor:
        self._pool_draws += n  # V-4 evidence: rows actually served to rollouts
        idx = torch.randint(0, self._pool.shape[0], (n,), device=self._pool.device)
        return self._pool[idx]

    def _install_sampler(self) -> None:
        if not self._installed and self.cfg.steer_rollouts and not self._fallback:
            if self._promise_baseline is None and self._recent_promises:
                self._promise_baseline = float(np.median(self._recent_promises))
                self._recent_promises.clear()
            self.agent.external_z_sampler = self._sample_pool
            self._installed = True

    def _uninstall_sampler(self) -> None:
        if self._installed:
            self.agent.external_z_sampler = None
            self._installed = False

    # ---------- main hook ----------
    def on_loop_iteration(self, obs, z, action, done_prev, t: int) -> None:
        if t < self.start_after or self._fallback:
            return
        t0 = time.perf_counter()
        if isinstance(action, np.ndarray):  # seed steps just ended; numpy actions
            action = torch.as_tensor(action, device=self.tracker.dev)
        if isinstance(done_prev, np.ndarray):
            done_prev = torch.as_tensor(done_prev, device=self.tracker.dev)
        result = self.tracker.update(obs, z, action, done_prev)
        # refit clock advances every iteration (review finding 4); observe()
        # gets env_steps=0 so segments don't double-count
        self.teacher.tick(self.num_envs)
        if result is not None:
            rr, z_closed = result
            finite = torch.isfinite(rr.regret) & torch.isfinite(rr.disagreement)
            self._window["n_nonfinite"] += int((~finite).sum())
            self._window["n_segments"] += int(finite.sum())
            if finite.any():
                rr_f = RolloutRegret(
                    promise=rr.promise[finite], realized=rr.realized[finite],
                    regret=rr.regret[finite], disagreement=rr.disagreement[finite],
                    horizon=rr.horizon[finite], bootstrapped=True,
                )
                phi = self.teacher.observe(
                    z_closed[finite], rr_f, disc_score=None, env_steps=0
                )
                self._window["phi_sum"] += float(phi.sum())
                self._recent_promises.extend(rr_f.promise.detach().cpu().tolist())
                if len(self._recent_promises) > 512:
                    del self._recent_promises[:-512]
            if self.teacher._fitted:
                self._refresh_pool_if_needed()
                self._install_sampler()
            # collapse guard (design §3.2): steered segments' promise falling
            # far below the pre-install baseline signals a degenerate pool
            if (
                self._installed
                and self._promise_baseline is not None
                and abs(self._promise_baseline) > 1e-6
                and len(self._recent_promises) >= 64
            ):
                cur = float(np.median(self._recent_promises))
                if cur < 0.1 * self._promise_baseline:
                    self._fallback = True
                    self._uninstall_sampler()
        # safety valve
        tot = self._window["n_segments"] + self._window["n_nonfinite"]
        if tot > 200 and self._window["n_nonfinite"] / tot > self.cfg.fallback_nonfinite_frac:
            self._fallback = True
            self._uninstall_sampler()
        self._window["overhead_ms"] += (time.perf_counter() - t0) * 1e3
        self._window["n_iters"] += 1

    def on_eval_boundary(self) -> None:
        self.tracker.reset()

    # ---------- pool ----------
    def _refresh_pool_if_needed(self) -> None:
        if self.teacher.fit_count != self._pool_fit_count or self._pool is None:
            zs = self.teacher.sample_rollout_z(self.cfg.pool_size, device="cpu")
            self._pool = zs.to(self.tracker.dev, non_blocking=True)
            self._pool_fit_count = self.teacher.fit_count

    # ---------- metrics ----------
    def metrics(self) -> dict:
        w = self._window
        arch_n = self.teacher._n
        s = self.teacher._s_arch[:arch_n]
        out = {
            "socrates/n_segments": w["n_segments"],
            "socrates/n_dropped_done": self.tracker.n_dropped_done,
            "socrates/n_dropped_short": self.tracker.n_dropped_short,
            "socrates/phi_mean": w["phi_sum"] / max(w["n_segments"], 1),
            "socrates/teacher_fitted": int(self.teacher._fitted),
            "socrates/pool_draws_total": self._pool_draws,
            "socrates/sampler_installed": int(self._installed),
            "socrates/pool_promise_median": (
                float(np.median(self._recent_promises)) if self._recent_promises else 0.0
            ),
            "socrates/promise_baseline": self._promise_baseline or 0.0,
            "socrates/fallback": int(self._fallback),
            "socrates/overhead_ms_per_iter": w["overhead_ms"] / max(w["n_iters"], 1),
            "socrates/archive_score_median": float(np.median(s)) if arch_n else 0.0,
            "socrates/regret_median": self.teacher._regret_q.median(),
            "socrates/regret_iqr": self.teacher._regret_q.iqr(),
            "socrates/disagree_median": self.teacher._disagree_q.median(),
        }
        self._log_csv(out)
        self._window = dict(n_segments=0, n_nonfinite=0, phi_sum=0.0, overhead_ms=0.0, n_iters=0)
        return out

    def _log_csv(self, row: dict) -> None:
        new = not self._log_path.exists()
        with self._log_path.open("a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                wr.writeheader()
            wr.writerow(row)
