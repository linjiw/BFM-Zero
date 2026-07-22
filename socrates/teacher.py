"""Fast (self-referential) teacher: frontier scoring + latent distribution steering.

The teacher consumes RolloutRegret batches produced by the training loop,
maintains a frontier-scored archive of recent prompts, periodically refits a
vMF mixture over the frontier, and serves the three actuator distributions:

    sample_rollout_z(n)   — prompts for env rollouts (vMF mix + uniform floor)
    clip_priorities(...)  — per-expert-window weights for tracking assignment
    relabel_weights(...)  — weights for the update-time relabeling stream

BFM-Zero integration points (see research/icra2027-draft/README.md):
    FBAgent.maybe_update_rollout_context  -> sample_rollout_z
    motion_lib.update_sampling_weight_by_id / expert buffer priorities
    FBcprAgent.sample_mixed_z             -> relabel_weights
"""

from __future__ import annotations

import dataclasses
import typing as tp

import numpy as np
import torch

from .regret import RolloutRegret
from .vmf import VMFMixture


@dataclasses.dataclass
class FrontierConfig:
    d: int = 256                    # latent dim (z lives on sphere radius sqrt(d))
    n_components: int = 16          # vMF mixture size
    archive_size: int = 65536       # recent (z, score) pairs kept
    refit_every: int = 100_000      # env steps between vMF refits
    uniform_floor: float = 0.2      # epsilon-mixture with uniform sphere
    tau_regret: float = 1.0         # sigmoid temperature on regret (auto-scaled)
    tau_disagree: float = 1.0       # exp temperature on disagreement (auto-scaled)
    tau_disc: float = 1.0           # sigmoid temperature on discriminator score
    auto_scale: bool = True         # scale taus to running percentiles
    kappa_max: float = 500.0
    min_expert_mass: float = 0.3    # CPR anchor: floor on expert-encoded share
    seed: int = 0


class FastTeacher:
    """Maintains the frontier distribution over the latent task sphere."""

    def __init__(self, cfg: FrontierConfig):
        self.cfg = cfg
        self.mix = VMFMixture(cfg.d, cfg.n_components, cfg.kappa_max, cfg.seed)
        self._fitted = False
        self.fit_count = 0  # increments on every successful refit
        self._z_arch = np.zeros((cfg.archive_size, cfg.d), dtype=np.float64)
        self._s_arch = np.zeros(cfg.archive_size, dtype=np.float64)
        self._n = 0
        self._ptr = 0
        self._steps_since_fit = 0
        # running stats for auto-scaling temperatures
        self._regret_q = _RunningQuantiles()
        self._disagree_q = _RunningQuantiles()

    # ---------- frontier score ----------
    def frontier_score(
        self,
        rr: RolloutRegret,
        disc_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """phi(z) = sigmoid(regret/tau_r) * exp(-u/tau_u) * sigmoid(d/tau_d).

        disc_score: optional [batch] mean z-conditioned discriminator reward along
        the rollout (log D/(1-D)); omitted -> plausibility gate disabled.
        """
        cfg = self.cfg
        regret = rr.regret
        disagree = rr.disagreement
        if cfg.auto_scale:
            self._regret_q.update(regret)
            self._disagree_q.update(disagree)
            # IQR/4 makes the sigmoid saturate outside the interquartile band,
            # giving strong (≈8:1) frontier/non-frontier weight separation
            tau_r = max(self._regret_q.iqr() / 4.0, 1e-6)
            tau_u = max(self._disagree_q.median(), 1e-6)
        else:
            tau_r, tau_u = cfg.tau_regret, cfg.tau_disagree
        # center regret at its median so "high regret" is relative to the cohort
        phi = torch.sigmoid((regret - self._regret_q.median_t(regret)) / tau_r)
        phi = phi * torch.exp(-disagree / tau_u)
        if disc_score is not None:
            phi = phi * torch.sigmoid(disc_score / cfg.tau_disc)
        return phi

    # ---------- archive + refit ----------
    def observe(
        self,
        z: torch.Tensor,
        rr: RolloutRegret,
        disc_score: torch.Tensor | None = None,
        env_steps: int = 0,
    ) -> torch.Tensor:
        """Record a batch of finished z-segments; refit mixture on schedule.

        z: [batch, d] prompts (sphere radius sqrt(d) or unit — normalized here).
        Returns the frontier scores [batch] (useful for logging).
        """
        phi = self.frontier_score(rr, disc_score)
        zn = torch.nn.functional.normalize(z, dim=-1).detach().cpu().numpy().astype(np.float64)
        s = phi.detach().cpu().numpy().astype(np.float64)
        m = len(zn)
        idx = (self._ptr + np.arange(m)) % self.cfg.archive_size
        self._z_arch[idx] = zn
        self._s_arch[idx] = s
        self._ptr = int((self._ptr + m) % self.cfg.archive_size)
        self._n = min(self._n + m, self.cfg.archive_size)
        self._steps_since_fit += env_steps
        if self._steps_since_fit >= self.cfg.refit_every and self._n >= 4 * self.cfg.n_components:
            self.refit()
            self._steps_since_fit = 0
        return phi

    def tick(self, env_steps: int) -> None:
        """Advance the refit clock without new segments (call every loop iter)."""
        self._steps_since_fit += env_steps
        if self._steps_since_fit >= self.cfg.refit_every and self._n >= 4 * self.cfg.n_components:
            self.refit()
            self._steps_since_fit = 0

    def refit(self) -> None:
        z = self._z_arch[: self._n]
        s = self._s_arch[: self._n]
        if (s > 0).sum() >= 4 * self.cfg.n_components:
            self.mix.fit(z, sample_weight=s)
            self._fitted = True
            self.fit_count += 1

    # ---------- actuators ----------
    def sample_rollout_z(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """[n, d] prompts on the sphere of radius sqrt(d): (1-eps) vMF + eps uniform."""
        cfg = self.cfg
        rng = self.mix.rng
        n_uni = int(round(n * cfg.uniform_floor)) if self._fitted else n
        n_mix = n - n_uni
        parts = []
        if n_mix > 0:
            parts.append(self.mix.sample(n_mix))
        if n_uni > 0:
            u = rng.standard_normal((n_uni, cfg.d))
            parts.append(u / np.linalg.norm(u, axis=1, keepdims=True))
        z = np.concatenate(parts) * np.sqrt(cfg.d)
        z = z[rng.permutation(len(z))]
        return torch.as_tensor(z, dtype=torch.float32, device=device)

    def window_priorities(self, window_z: torch.Tensor) -> torch.Tensor:
        """Priorities for expert windows/clips: mixture density at their encodings.

        window_z: [m, d] backward-encoded expert windows (any radius). Returns
        [m] positive weights (softmax of log-density), floored so no window
        starves — replaces/augments the EMD-exponential clip prioritization.
        """
        if not self._fitted:
            return torch.ones(window_z.shape[0])
        zn = torch.nn.functional.normalize(window_z, dim=-1).cpu().numpy().astype(np.float64)
        logp = self.mix.log_prob(zn)
        w = np.exp(logp - logp.max())
        w = 0.1 / len(w) + 0.9 * w / w.sum()  # 10% uniform floor
        return torch.as_tensor(w / w.sum(), dtype=torch.float32)

    def relabel_mixture(self) -> tp.Dict[str, float]:
        """Adaptive (goal, expert, uniform) mixture for update-time relabeling.

        Shifts mass from uniform toward frontier sampling once fitted, but never
        below the CPR expert anchor floor.
        """
        cfg = self.cfg
        if not self._fitted:
            return {"goal": 0.2, "expert": 0.6, "uniform": 0.2, "frontier": 0.0}
        expert = max(cfg.min_expert_mass, 0.4)
        frontier = 0.3
        goal = 0.15
        uniform = max(1.0 - expert - frontier - goal, 0.05)
        return {"goal": goal, "expert": expert, "uniform": uniform, "frontier": frontier}


class _RunningQuantiles:
    """Cheap reservoir for median/IQR of streaming scalars (float64, size 4096)."""

    def __init__(self, size: int = 4096, seed: int = 0):
        self.buf = np.zeros(size, dtype=np.float64)
        self.n = 0
        self.seen = 0
        self.rng = np.random.default_rng(seed)

    def update(self, x: torch.Tensor) -> None:
        v = x.detach().float().cpu().numpy().ravel()
        for val in v:
            self.seen += 1
            if self.n < len(self.buf):
                self.buf[self.n] = val
                self.n += 1
            else:  # reservoir sampling
                j = self.rng.integers(0, self.seen)
                if j < len(self.buf):
                    self.buf[j] = val

    def median(self) -> float:
        return float(np.median(self.buf[: self.n])) if self.n else 0.0

    def median_t(self, like: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.median(), dtype=like.dtype, device=like.device)

    def iqr(self) -> float:
        if self.n < 4:
            return 1.0
        q75, q25 = np.percentile(self.buf[: self.n], [75, 25])
        return float(max(q75 - q25, 1e-6))
