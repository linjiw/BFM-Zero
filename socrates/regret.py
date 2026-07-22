"""Self-consistency regret for forward-backward models.

For a rollout executed under prompt z from state s0:

    promise(z)  = F(s0, a0, z)^T z          (model's predicted discounted return
                                             for the implicit reward r_z)
    realized(z) = sum_t gamma^t B(s_{t+1})^T z   (+ optional bootstrap tail)
    regret(z)   = promise(z) - realized(z)

Both are measurable from tensors the FB training loop already produces.
The implicit reward of task z is r_z(s) = B(s)^T z, which is exactly the reward
whose FB embedding is z when E[B B^T] = I (enforced by FB's orthonormality
regularizer); `cov_correction` applies the empirical (E[B B^T])^{-1} when that
assumption drifts.

All functions are torch, batched, and gradient-free (wrap in no_grad by caller
or rely on the inference_mode decorators here).
"""

from __future__ import annotations

import dataclasses
import typing as tp

import torch


@dataclasses.dataclass
class RolloutRegret:
    """Per-rollout regret diagnostics (all tensors shaped [batch]).

    horizon may be a scalar (uniform-boundary batches from RegretEstimator)
    or a [batch] tensor (staggered segments from VectorRegretTracker).
    """

    promise: torch.Tensor        # F(s0,a0,z)^T z, ensemble mean
    realized: torch.Tensor       # sum_t gamma^t B(s_{t+1})^T z (+ tail)
    regret: torch.Tensor         # promise - realized
    disagreement: torch.Tensor   # ensemble disagreement of the promise
    horizon: "int | torch.Tensor"
    bootstrapped: bool

    def frontier_mask(self, regret_min: float, disagree_max: float) -> torch.Tensor:
        """Boolean mask of rollouts at the learnable frontier."""
        return (self.regret > regret_min) & (self.disagreement < disagree_max)


def ensemble_promise(
    F_out: torch.Tensor, z: torch.Tensor
) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Promise and ensemble disagreement from a forward-map output.

    Args:
        F_out: [n_parallel, batch, d] forward-map ensemble output F(s0, a0, z).
        z:     [batch, d] prompts.

    Returns:
        (promise_mean [batch], disagreement [batch]) where disagreement is the
        mean absolute pairwise difference of per-member promises — the same
        statistic FB-CPR uses for pessimism (fb/agent.py get_targets_uncertainty).
    """
    if F_out.dim() != 3:
        raise ValueError(f"F_out must be [n_parallel, batch, d], got {tuple(F_out.shape)}")
    q = (F_out * z.unsqueeze(0)).sum(-1)  # [P, batch]
    p = q.shape[0]
    mean = q.mean(dim=0)
    if p == 1:
        return mean, torch.zeros_like(mean)
    diffs = (q.unsqueeze(0) - q.unsqueeze(1)).abs()  # [P, P, batch]
    disagreement = diffs.sum(dim=(0, 1)) / (p * p - p)
    return mean, disagreement


@torch.inference_mode()
def realized_return(
    B_next: torch.Tensor,
    z: torch.Tensor,
    gamma: float,
    *,
    done: torch.Tensor | None = None,
    tail_promise: torch.Tensor | None = None,
    cov_inv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Discounted realized return of task z along a rollout.

        realized = sum_{t=0}^{H-1} gamma^t B(s_{t+1})^T M z   (+ gamma^H tail)

    Args:
        B_next: [T, batch, d] backward embeddings of next states along rollout.
        z:      [batch, d] prompts (one per env/rollout).
        gamma:  discount factor.
        done:   optional [T, batch] bool; rewards after the first done are masked.
        tail_promise: optional [batch] bootstrap F(s_H, a_H, z)^T z for truncation
            correction; added with weight gamma^H (masked by not-done).
        cov_inv: optional [d, d] empirical (E[B B^T]/d ... )^{-1} correction; when
            given, the implicit reward uses r_z(s) = B(s)^T cov_inv z.

    Returns:
        [batch] realized discounted returns.
    """
    T = B_next.shape[0]
    zz = z if cov_inv is None else z @ cov_inv.T
    rewards = torch.einsum("tbd,bd->tb", B_next, zz)  # [T, batch]
    discounts = gamma ** torch.arange(T, device=B_next.device, dtype=rewards.dtype)
    if done is not None:
        # alive[t] = 1 until the first done (inclusive of the terminal reward step)
        alive = (~done).cumprod(dim=0).to(rewards.dtype)
        alive = torch.cat([torch.ones_like(alive[:1]), alive[:-1]], dim=0)
        rewards = rewards * alive
    out = (discounts.unsqueeze(-1) * rewards).sum(dim=0)
    if tail_promise is not None:
        tail_alive = 1.0 if done is None else (~done).all(dim=0).to(out.dtype)
        out = out + (gamma ** T) * tail_promise * tail_alive
    return out


class RegretEstimator:
    """Streaming self-consistency regret over training rollouts.

    Designed to sit inside the BFM-Zero training loop: the loop already computes
    obs at every step and holds per-env prompts z; this class only needs
    (i) one forward-map call at each rollout segment start, and (ii) backward-map
    outputs of next observations, which FB training computes anyway for its own
    losses (or which cost one extra small-MLP pass).

    Usage per z-segment (between prompt refreshes, e.g. 100 steps):
        est.begin(z, F_out_at_start)          # F ensemble output at segment start
        est.step(B_of_next_obs, done)         # every env step
        result = est.finish(tail_F_out=None)  # -> RolloutRegret
    """

    def __init__(self, gamma: float, cov_inv: torch.Tensor | None = None):
        self.gamma = gamma
        self.cov_inv = cov_inv
        self._reset()

    def _reset(self):
        self._z = None
        self._promise = None
        self._disagree = None
        self._acc = None
        self._alive = None
        self._t = 0

    @torch.inference_mode()
    def begin(self, z: torch.Tensor, F_out: torch.Tensor) -> None:
        self._reset()
        self._z = z
        self._promise, self._disagree = ensemble_promise(F_out, z)
        self._acc = torch.zeros_like(self._promise)
        self._alive = torch.ones_like(self._promise)
        self._t = 0

    @torch.inference_mode()
    def step(self, B_next: torch.Tensor, done: torch.Tensor | None = None) -> None:
        """B_next: [batch, d] backward embedding of the next state; done: [batch]."""
        if self._z is None:
            raise RuntimeError("call begin() first")
        zz = self._z if self.cov_inv is None else self._z @ self.cov_inv.T
        r = (B_next * zz).sum(-1)
        self._acc = self._acc + (self.gamma ** self._t) * r * self._alive
        if done is not None:
            self._alive = self._alive * (~done).to(self._alive.dtype)
        self._t += 1

    @torch.inference_mode()
    def finish(self, tail_F_out: torch.Tensor | None = None) -> RolloutRegret:
        realized = self._acc
        bootstrapped = tail_F_out is not None
        if bootstrapped:
            tail, _ = ensemble_promise(tail_F_out, self._z)
            realized = realized + (self.gamma ** self._t) * tail * self._alive
        out = RolloutRegret(
            promise=self._promise,
            realized=realized,
            regret=self._promise - realized,
            disagreement=self._disagree,
            horizon=self._t,
            bootstrapped=bootstrapped,
        )
        self._reset()
        return out


@torch.inference_mode()
def empirical_B_cov_inv(B_samples: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
    """(E[B B^T] + ridge I)^{-1} from B outputs [N, d]; identity-close if
    FB's orthonormality regularizer is doing its job (then correction ≈ no-op)."""
    n, d = B_samples.shape
    cov = B_samples.T @ B_samples / n
    return torch.linalg.inv(cov + ridge * torch.eye(d, device=B_samples.device, dtype=B_samples.dtype))
