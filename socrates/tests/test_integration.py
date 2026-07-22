"""V-1/V-2 tests for the training-loop integration (design §5).

Uses a scripted fake FB model so expected segment emissions are exact.
Run: uv run python socrates/tests/test_integration.py
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from socrates.integration import SocratesHook, SocratesRunConfig, VectorRegretTracker


class FakeModel:
    """B(obs) = obs['state'][:, :d]; F^T z = promise_val + drift*(call index);
    act = zeros. Deterministic so segment math is checkable by hand.

    promise_drift makes F time-varying: a regression that recomputes the
    promise at segment CLOSE instead of capturing it at OPEN changes the
    expected constants (validation-review condition 4).
    """

    def __init__(self, d=4, promise_val=2.0, n_parallel=2, device="cpu", promise_drift=0.0):
        self.d = d
        self.device = device
        self.promise_val = promise_val
        self.promise_drift = promise_drift
        self.n_parallel = n_parallel
        self.cfg = types.SimpleNamespace(archi=types.SimpleNamespace(z_dim=d))
        self.n_forward_calls = 0
        self.n_backward_calls = 0

    def backward_map(self, obs):
        self.n_backward_calls += 1
        return obs["state"][:, : self.d].clone()

    def forward_map(self, obs, z, action):
        pv = self.promise_val + self.promise_drift * self.n_forward_calls
        self.n_forward_calls += 1
        n = z.shape[0]
        # F^T z == pv for every row/member (z has norm sqrt(d) -> F = pv*z/d)
        F = (pv / self.d) * z.unsqueeze(0).expand(self.n_parallel, n, self.d)
        return F.clone()

    def act(self, obs, z, mean=True):
        return torch.zeros(z.shape[0], 3)


def _mk(E=3, d=4, gamma=0.5, min_len=2, promise_drift=0.0):
    model = FakeModel(d=d, promise_drift=promise_drift)
    cfg = SocratesRunConfig(min_seg_len=min_len, z_change_tol=1e-6)
    tr = VectorRegretTracker(model, num_envs=E, gamma=gamma, cfg=cfg)
    return model, tr


def _obs(E, d, val):
    # state rows -> B = val * ones(d)
    return {"state": torch.full((E, d), float(val))}


def _z(E, d, seedrow):
    # distinct unit-sphere-of-radius-sqrt(d) rows
    z = torch.zeros(E, d)
    for i in range(E):
        z[i, (seedrow + i) % d] = np.sqrt(d)
    return z


def test_segment_lifecycle_and_reward_indexing():
    """Two iterations same z, then a z switch: acc must be B1·z*γ^0 + B2·z*γ^1,
    realized must add γ^2·tail; promise captured at segment START.

    promise_drift=1.0 makes F return 2.0 on its first call (segment open) and
    3.0/4.0/... later — so the assertions below FAIL if the implementation
    recomputes the promise at close (call #2) or uses the tail call's value.
    """
    E, d, gamma = 1, 4, 0.5
    model, tr = _mk(E=E, d=d, gamma=gamma, min_len=2, promise_drift=1.0)
    z1 = _z(E, d, 0)  # e0 -> z on axis 0, magnitude 2
    a = torch.zeros(E, 3)
    done = torch.zeros(E, dtype=torch.bool)

    # iter 1: opens segment (no reward credited — no active segment yet)
    out = tr.update(_obs(E, d, 1.0), z1, a, done)
    assert out is None and tr.active.all() and tr.reward_count[0] == 0

    # iter 2: credits B(obs)·z = 3.0*2 (state=3 -> B=[3,3,3,3], z=[2,0,0,0] -> 6) at γ^0
    out = tr.update(_obs(E, d, 3.0), z1, a, done)
    assert out is None
    assert torch.allclose(tr.acc, torch.tensor([6.0])), tr.acc
    assert tr.reward_count[0] == 1

    # iter 3: credits B·z = 5*2 = 10 at γ^1 -> acc = 6 + 5 = 11
    out = tr.update(_obs(E, d, 5.0), z1, a, done)
    assert torch.allclose(tr.acc, torch.tensor([11.0])), tr.acc

    # iter 4: z switches. First credit B·z_old = 7*2=14 at γ^2 -> acc = 14.5;
    # then close with tail. F-call ledger: call#0 = open (pv=2.0, the promise),
    # call#1 = tail (pv=3.0). realized = 14.5 + γ^3 * 3.0; promise stays 2.0.
    z2 = _z(E, d, 1)
    out = tr.update(_obs(E, d, 7.0), z2, a, done)
    assert out is not None
    rr, z_closed = out
    assert torch.allclose(z_closed, z1)
    exp_realized = 14.5 + (gamma ** 3) * 3.0
    assert torch.allclose(rr.realized, torch.tensor([exp_realized])), rr.realized
    assert torch.allclose(rr.promise, torch.tensor([2.0])), "promise must be captured at OPEN, not recomputed"
    assert torch.allclose(rr.regret, torch.tensor([2.0 - exp_realized]))
    assert rr.horizon.item() == 3
    # new segment opened under z2
    assert tr.active.all() and torch.allclose(tr.z_cur, z2) and tr.acc[0] == 0


def test_done_segments_dropped_and_short_segments_filtered():
    E, d = 2, 4
    model, tr = _mk(E=E, d=d, min_len=3)
    z = _z(E, d, 0)
    a = torch.zeros(E, 3)
    no = torch.zeros(E, dtype=torch.bool)

    tr.update(_obs(E, d, 1.0), z, a, no)           # open both
    tr.update(_obs(E, d, 1.0), z, a, no)           # len 1
    # env0 episode ended; env1 switches z after only 1 reward (below min_len 3)
    done = torch.tensor([True, False])
    z_new = z.clone()
    z_new[1] = _z(1, d, 2)[0]
    out = tr.update(_obs(E, d, 1.0), z_new, a, done)
    assert out is None                              # env0 dropped (done), env1 too short
    assert tr.n_dropped_done == 1 and tr.n_dropped_short == 1
    assert tr.active.all()                          # both reopened


def test_no_credit_on_reset_row():
    """done_prev rows must NOT get the post-reset obs credited as reward."""
    E, d = 1, 4
    model, tr = _mk(E=E, d=d, min_len=1)
    z = _z(E, d, 0)
    a = torch.zeros(E, 3)
    tr.update(_obs(E, d, 1.0), z, a, torch.zeros(E, dtype=torch.bool))
    tr.update(_obs(E, d, 1.0), z, a, torch.zeros(E, dtype=torch.bool))
    acc_before = tr.acc.clone()
    tr.update(_obs(E, d, 99.0), z, a, torch.ones(E, dtype=torch.bool))  # reset row
    # segment dropped; new segment must start at 0, not contain 99-credit
    assert tr.acc[0] == 0.0 and tr.n_dropped_done == 1
    assert acc_before[0] != 0.0


def test_eval_boundary_reset_discards_state():
    E, d = 2, 4
    model, tr = _mk(E=E, d=d)
    z = _z(E, d, 0)
    a = torch.zeros(E, 3)
    tr.update(_obs(E, d, 1.0), z, a, torch.zeros(E, dtype=torch.bool))
    assert tr.active.all()
    tr.reset()
    assert not tr.active.any()


def test_hook_noop_before_start_and_fallback_uninstalls():
    E, d = 2, 4
    model = FakeModel(d=d)
    cfg = SocratesRunConfig(min_seg_len=1, pool_size=8)
    agent = types.SimpleNamespace(external_z_sampler=None)
    hook = SocratesHook(model, agent, num_envs=E, gamma=0.5, cfg=cfg,
                        work_dir="/tmp", start_after_steps=100)
    z = _z(E, d, 0)
    a = np.zeros((E, 3), dtype=np.float32)
    done = np.zeros(E, dtype=bool)
    hook.on_loop_iteration(_obs(E, d, 1.0), z, a, done, t=0)  # before start
    assert model.n_backward_calls == 0                        # true no-op
    hook.on_loop_iteration(_obs(E, d, 1.0), z, a, done, t=100)
    assert model.n_backward_calls == 1                        # active after start
    # forced fallback detaches the sampler
    hook._installed = True
    agent.external_z_sampler = lambda n: None
    hook._fallback = True
    hook._uninstall_sampler()
    assert agent.external_z_sampler is None


def test_collapse_guard_trips_on_promise_drop():
    """If steered segments' median promise falls below 10% of the pre-install
    baseline, the guard must trip fallback and uninstall the sampler."""
    E, d = 4, 4
    model = FakeModel(d=d, promise_val=100.0)
    cfg = SocratesRunConfig(min_seg_len=1, pool_size=8, n_components=2,
                            refit_every_env_steps=E * 2, archive_size=512)
    agent = types.SimpleNamespace(external_z_sampler=None)
    hook = SocratesHook(model, agent, num_envs=E, gamma=0.5, cfg=cfg,
                        work_dir="/tmp", start_after_steps=0)
    rng = np.random.default_rng(1)
    done = np.zeros(E, dtype=bool)
    a = np.zeros((E, 3), dtype=np.float32)

    def z_batch():
        zr = torch.as_tensor(rng.standard_normal((E, d)), dtype=torch.float32)
        return float(np.sqrt(d)) * torch.nn.functional.normalize(zr, dim=-1)

    # phase 1: healthy promises -> teacher fits, sampler installs, baseline set
    for i in range(30):
        hook.on_loop_iteration(_obs(E, d, 0.1), z_batch(), a, done, t=i * E)
    assert hook._installed and hook._promise_baseline is not None
    assert hook._promise_baseline > 50.0
    # phase 2: promises collapse two orders of magnitude
    model.promise_val = 0.5
    for i in range(30, 80):
        hook.on_loop_iteration(_obs(E, d, 0.1), z_batch(), a, done, t=i * E)
        if hook._fallback:
            break
    assert hook._fallback, "collapse guard did not trip"
    assert agent.external_z_sampler is None, "sampler not uninstalled on fallback"


def test_hook_end_to_end_fits_teacher_and_installs_pool():
    """Feed alternating z's so segments close every other iteration; teacher
    should fit and install the sampler on the fake agent."""
    E, d = 16, 8
    model = FakeModel(d=d, promise_val=10.0)
    cfg = SocratesRunConfig(min_seg_len=1, pool_size=32, n_components=2,
                            refit_every_env_steps=E * 4, archive_size=1024)
    agent = types.SimpleNamespace(external_z_sampler=None)
    hook = SocratesHook(model, agent, num_envs=E, gamma=0.5, cfg=cfg,
                        work_dir="/tmp", start_after_steps=0)
    rng = np.random.default_rng(0)
    done = np.zeros(E, dtype=bool)
    a = np.zeros((E, 3), dtype=np.float32)
    for i in range(60):
        zr = torch.as_tensor(rng.standard_normal((E, d)), dtype=torch.float32)
        zr = np.sqrt(d) * torch.nn.functional.normalize(zr, dim=-1)
        hook.on_loop_iteration(_obs(E, d, 0.1), zr, a, done, t=i * E)
    m = hook.metrics()
    assert m["socrates/n_segments"] > 100, m
    assert m["socrates/teacher_fitted"] == 1
    assert agent.external_z_sampler is not None
    zs = agent.external_z_sampler(5)
    assert zs.shape == (5, d)
    assert torch.allclose(zs.norm(dim=-1), torch.full((5,), float(np.sqrt(d))), atol=1e-4)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
