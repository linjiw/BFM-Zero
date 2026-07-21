"""Unit tests for the SOCRATES core: vMF math, regret estimator, teacher loop.

Run:  uv run python -m pytest socrates/tests/ -q
  or: uv run python socrates/tests/test_socrates.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from socrates.regret import (
    RegretEstimator,
    empirical_B_cov_inv,
    ensemble_promise,
    realized_return,
)
from socrates.teacher import FastTeacher, FrontierConfig
from socrates.vmf import VMFMixture, kappa_mle, log_vmf_normalizer, sample_vmf


# --------------------------------------------------------------------------
# vMF distribution
# --------------------------------------------------------------------------

def test_vmf_sampler_mean_direction_and_concentration():
    """Sampled mean resultant length must match the analytic A_d(kappa) =
    I_{d/2}(k)/I_{d/2-1}(k), and the mean direction must align with mu."""
    from scipy import special as sp

    rng = np.random.default_rng(0)
    d, kappa, n = 64, 50.0, 20000
    mu = np.zeros(d)
    mu[0] = 1.0
    x = sample_vmf(mu, kappa, n, rng)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-9)
    resultant = x.mean(axis=0)
    rbar = np.linalg.norm(resultant)
    a_d = sp.ive(d / 2, kappa) / sp.ive(d / 2 - 1, kappa)  # scaling cancels
    assert abs(rbar - a_d) < 0.01, f"rbar {rbar:.4f} vs A_d {a_d:.4f}"
    cos = resultant @ mu / rbar
    assert cos > 0.999


def test_kappa_mle_roundtrip():
    """kappa -> samples -> kappa_hat should approximately recover kappa."""
    rng = np.random.default_rng(1)
    d = 256
    for kappa in [5.0, 50.0, 200.0]:
        mu = rng.standard_normal(d)
        mu /= np.linalg.norm(mu)
        x = sample_vmf(mu, kappa, 20000, rng)
        rbar = np.linalg.norm(x.mean(axis=0))
        k_hat = float(kappa_mle(np.array([rbar]), d)[0])
        assert abs(k_hat - kappa) / kappa < 0.1, f"kappa {kappa} -> {k_hat:.1f}"


def test_log_normalizer_integrates_to_one():
    """MC check: E_{x~Unif}[f(x;mu,kappa)] * area(S^{d-1}) = 1."""
    rng = np.random.default_rng(2)
    d, kappa, n = 16, 8.0, 400000
    mu = np.zeros(d)
    mu[0] = 1.0
    x = rng.standard_normal((n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    from scipy import special as sp

    log_area = math.log(2.0) + (d / 2.0) * math.log(math.pi) - sp.gammaln(d / 2.0)
    logf = log_vmf_normalizer(d, np.array([kappa]))[0] + kappa * (x @ mu)
    est = np.exp(sp.logsumexp(logf) - math.log(n) + log_area)
    assert abs(est - 1.0) < 0.05, f"density integrates to {est:.3f}"


def test_vmf_mixture_em_recovers_components():
    """EM on 3 well-separated components recovers means and rough kappas."""
    rng = np.random.default_rng(3)
    d, n_per = 32, 3000
    mus = np.eye(d)[:3]
    kappas = [80.0, 80.0, 80.0]
    x = np.concatenate([sample_vmf(mus[k], kappas[k], n_per, rng) for k in range(3)])
    mix = VMFMixture(d, 3, seed=4).fit(x, n_iter=50)
    # each true mean should be close to some fitted mean
    cos = mix.mus @ mus.T  # [3 fitted, 3 true]
    matched = (cos.max(axis=0) > 0.99).all()
    assert matched, f"max cosines {cos.max(axis=0)}"
    assert np.all(mix.kappas > 40), f"kappas {mix.kappas}"
    assert np.allclose(mix.weights, 1 / 3, atol=0.05)


def test_vmf_mixture_weighted_fit_focuses_on_high_weight_region():
    """With weights concentrated on one cluster, the mixture mass follows."""
    rng = np.random.default_rng(5)
    d = 32
    x = np.concatenate(
        [sample_vmf(np.eye(d)[0], 60.0, 2000, rng), sample_vmf(np.eye(d)[1], 60.0, 2000, rng)]
    )
    w = np.concatenate([np.ones(2000), 0.01 * np.ones(2000)])
    mix = VMFMixture(d, 4, seed=6).fit(x, sample_weight=w)
    z = mix.sample(4000)
    frac_c0 = float((z @ np.eye(d)[0] > z @ np.eye(d)[1]).mean())
    assert frac_c0 > 0.9, f"only {frac_c0:.2f} mass on high-weight cluster"


# --------------------------------------------------------------------------
# Regret estimator — synthetic FB model with computable ground truth
# --------------------------------------------------------------------------

class _SyntheticFB:
    """A tiny world where F^T B IS the exact successor measure.

    Deterministic cyclic chain over m states; policy advances one state per
    step. B = orthonormal basis (scaled), so the true discounted return of
    task z from state i is sum_t gamma^t B[(i+1+t) % m]^T z, and we can set
    F(s_i, z) to exactly that value's vector form: F(s_i,z) = sum_t gamma^t
    B[(i+1+t) % m] (z-independent, linear-in-B world)."""

    def __init__(self, m=8, d=8, gamma=0.9):
        assert d >= m
        self.m, self.d, self.gamma = m, d, gamma
        self.B = np.sqrt(d) * np.eye(d)[:m]  # rows: B(s_i), sphere radius sqrt(d)
        # F rows: discounted sum over the infinite cyclic future
        F = np.zeros((m, d))
        for i in range(m):
            for t in range(500):  # geometric tail converges fast
                F[i] += gamma**t * self.B[(i + 1 + t) % m]
        self.F = F

    def promise(self, i, z):  # F(s_i)^T z, exact
        return self.F[i] @ z

    def rollout_B(self, i, H):  # B(s_{t+1}) for t = 0..H-1
        return np.stack([self.B[(i + 1 + t) % self.m] for t in range(H)])


def test_regret_zero_for_perfect_model_with_bootstrap():
    """Perfect F, perfect policy => promise == realized (with tail bootstrap)."""
    world = _SyntheticFB()
    gamma, H, batch = world.gamma, 12, 5
    rng = np.random.default_rng(7)
    z = rng.standard_normal((batch, world.d))
    z = np.sqrt(world.d) * z / np.linalg.norm(z, axis=1, keepdims=True)
    zt = torch.as_tensor(z, dtype=torch.float64)

    est = RegretEstimator(gamma=gamma)
    starts = rng.integers(0, world.m, size=batch)
    F0 = torch.as_tensor(
        np.stack([world.F[i] for i in starts]), dtype=torch.float64
    ).unsqueeze(0)  # ensemble of 1
    est.begin(zt, F0)
    for t in range(H):
        Bn = torch.as_tensor(
            np.stack([world.B[(i + 1 + t) % world.m] for i in starts]), dtype=torch.float64
        )
        est.step(Bn)
    # bootstrap tail with F at the state reached after H steps
    FH = torch.as_tensor(
        np.stack([world.F[(i + H) % world.m] for i in starts]), dtype=torch.float64
    ).unsqueeze(0)
    rr = est.finish(tail_F_out=FH)
    assert torch.allclose(rr.regret, torch.zeros_like(rr.regret), atol=1e-8), rr.regret


def test_regret_positive_for_underperforming_policy():
    """If the rollout achieves less than F promises (frozen robot), regret > 0
    for tasks whose implicit reward the frozen state doesn't collect."""
    world = _SyntheticFB()
    gamma, H = world.gamma, 40
    z = torch.as_tensor(world.B[3], dtype=torch.float64).unsqueeze(0)  # task: be at s_3
    est = RegretEstimator(gamma=gamma)
    F0 = torch.as_tensor(world.F[0], dtype=torch.float64).reshape(1, 1, -1)
    est.begin(z, F0)
    for _ in range(H):  # policy broken: never leaves s_0, B(next)=B(s_0)
        est.step(torch.as_tensor(world.B[0], dtype=torch.float64).unsqueeze(0))
    rr = est.finish()
    # promise: gamma^2 * d * (1/(1-gamma^m)) > 0; realized: 0 (B_0 ⊥ z)
    assert rr.promise.item() > 1.0
    assert abs(rr.realized.item()) < 1e-9
    assert rr.regret.item() > 1.0


def test_ensemble_disagreement_zero_for_identical_members():
    F_out = torch.randn(1, 6, 8).repeat(2, 1, 1)
    z = torch.randn(6, 8)
    _, dis = ensemble_promise(F_out, z)
    assert torch.allclose(dis, torch.zeros_like(dis))
    F2 = F_out.clone()
    F2[1] += 1.0
    _, dis2 = ensemble_promise(F2, z)
    assert (dis2 > 0).all()


def test_realized_return_done_masking_and_cov_correction():
    T, batch, d = 5, 3, 4
    B = torch.ones(T, batch, d)
    z = torch.ones(batch, d)
    out_full = realized_return(B, z, gamma=0.5)
    expected = d * sum(0.5**t for t in range(T))
    assert torch.allclose(out_full, torch.full((batch,), expected))
    done = torch.zeros(T, batch, dtype=torch.bool)
    done[1, 0] = True  # env 0 terminates after step 1 -> collects t=0,1 only
    out_masked = realized_return(B, z, gamma=0.5, done=done)
    assert torch.allclose(out_masked[0], torch.tensor(d * (1 + 0.5)))
    assert torch.allclose(out_masked[1:], out_full[1:])
    # cov correction: B with covariance 2I halves the implicit reward
    cov_inv = empirical_B_cov_inv(math.sqrt(2.0) * torch.randn(50000, d), ridge=0.0)
    assert torch.allclose(cov_inv, 0.5 * torch.eye(d), atol=0.05)


# --------------------------------------------------------------------------
# Teacher loop
# --------------------------------------------------------------------------

def test_teacher_end_to_end_steers_toward_high_regret_region():
    """Feed the teacher synthetic segments where regret is high only in one
    hemisphere; after refit, sampled prompts must concentrate there."""
    from socrates.regret import RolloutRegret

    d = 32
    cfg = FrontierConfig(d=d, n_components=4, refit_every=1, uniform_floor=0.1, seed=8)
    teacher = FastTeacher(cfg)
    rng = np.random.default_rng(9)
    axis = np.eye(d)[0]
    for _ in range(20):
        z = rng.standard_normal((512, d))
        z = np.sqrt(d) * z / np.linalg.norm(z, axis=1, keepdims=True)
        zt = torch.as_tensor(z, dtype=torch.float32)
        aligned = torch.as_tensor((z / np.sqrt(d)) @ axis > 0.0, dtype=torch.float32)
        rr = RolloutRegret(
            promise=aligned * 5.0,                     # high regret iff z·axis>0
            realized=torch.zeros(512),
            regret=aligned * 5.0,
            disagreement=torch.full((512,), 0.01),     # confident everywhere
            horizon=100,
            bootstrapped=False,
        )
        teacher.observe(zt, rr, env_steps=1)
    assert teacher._fitted
    zs = teacher.sample_rollout_z(4000).numpy() / np.sqrt(d)
    frac = float((zs @ axis > 0).mean())
    assert frac > 0.75, f"only {frac:.2f} of samples in high-regret hemisphere"
    # uncertain-region gating: same regret but huge disagreement -> low phi
    rr_uncertain = RolloutRegret(
        promise=torch.full((512,), 5.0),
        realized=torch.zeros(512),
        regret=torch.full((512,), 5.0),
        disagreement=torch.full((512,), 100.0),
        horizon=100,
        bootstrapped=False,
    )
    phi_u = teacher.frontier_score(rr_uncertain)
    rr_confident = RolloutRegret(
        promise=torch.full((512,), 5.0),
        realized=torch.zeros(512),
        regret=torch.full((512,), 5.0),
        disagreement=torch.full((512,), 0.001),
        horizon=100,
        bootstrapped=False,
    )
    phi_c = teacher.frontier_score(rr_confident)
    assert (phi_c.mean() > 5 * phi_u.mean()).item(), (phi_c.mean(), phi_u.mean())


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
