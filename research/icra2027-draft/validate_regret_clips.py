"""Stage 2 validation: does self-consistency regret predict per-clip tracking EMD?

For each motion clip (sampled across the EMD range of the official eval CSV):
  1. Build the clip's tracking z-schedule z_t = project_z(B(s^exp_{t+1})) — the
     same encoding the tracking eval uses.
  2. Compute the model's PROMISE along the clip at the expert's own states:
     P_t = mean_k F_k(s^exp_t, a_t, z_t)·z_t with a_t = actor(s^exp_t, z_t).
  3. Compute the EXPERT-REALIZED return R_t = sum_{u>=t} gamma^{u-t} B(s^exp_{u+1})·z_t
     (what a perfect tracker would collect for task z_t).
  4. Over-promise proxy: OP(clip) = mean_t [P_t − R_t] — how much the model's
     promise exceeds what even a PERFECT tracker would collect for these z's.
     Since the expert realization upper-bounds the policy's (r_z rewards being
     near the next expert state), OP lower-bounds the true self-consistency
     regret P − R_policy. High OP = model confidently over-promises = frontier.

Hypothesis (paper's frontier claim): OP correlates positively with per-clip EMD
from the official eval at the same checkpoint (211.2M steps).
Measured (2026-07-21, 40 stratified clips): Spearman +0.744 (p=3.9e-8).

Runs with the MuJoCo backend (no Isaac needed). Expert obs lack history_actor;
we feed zeros there (the actor/F see a reset-like history) — noted as a
limitation; B (which defines z) uses only state+privileged, unaffected.

Usage: uv run python research/icra2027-draft/validate_regret_clips.py --n-clips 48
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils._pytree import tree_map

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humanoidverse.agents.load_utils import load_model_from_checkpoint_dir  # noqa: E402

CKPT_ROOT = REPO / "research/checkpoint_official"
GAMMA = 0.98


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-clips", type=int, default=48)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-len", type=int, default=250)
    args = ap.parse_args()
    dev = torch.device(args.device)

    # ---- pick clips stratified by final-eval EMD ----
    ev = pd.read_csv(CKPT_ROOT / "humanoidverse_tracking_eval.csv")
    ev = ev[ev.timestep == ev.timestep.max()].reset_index(drop=True)
    ev = ev.sort_values("emd").reset_index(drop=True)
    take = np.linspace(0, len(ev) - 1, args.n_clips).astype(int)
    chosen = ev.iloc[take][["motion_id", "motion_name", "emd"]].reset_index(drop=True)
    print(f"{len(chosen)} clips, EMD range [{chosen.emd.min():.2f}, {chosen.emd.max():.2f}]")

    # ---- model ----
    model = load_model_from_checkpoint_dir(CKPT_ROOT / "checkpoint", device=str(dev))
    model.train(False)

    # ---- env (mujoco backend; training data pkl for identical clip ids) ----
    from humanoidverse.agents.envs.humanoidverse_isaac import HumanoidVerseIsaacConfig
    from humanoidverse.utils.helpers import get_backward_observation

    config = json.load(open(CKPT_ROOT / "config.json"))
    env_conf = config["env"]
    env_conf["lafan_tail_path"] = str(REPO / "humanoidverse/data/lafan_29dof_10s-clipped.pkl")
    env_conf["hydra_overrides"].append("simulator=mujoco")
    env_conf["hydra_overrides"].append("env.config.headless=True")
    env_conf["device"] = str(dev)
    use_root_height = env_conf.get("root_height_obs", False)
    wrapped_env, _ = HumanoidVerseIsaacConfig(**env_conf).build(1)
    env = wrapped_env._env

    rows = []
    for _, clip in chosen.iterrows():
        mid = int(clip.motion_id)
        try:
            env.set_is_evaluating(mid)
            obs, _ = get_backward_observation(env, 0, use_root_height_obs=use_root_height)
        except Exception as e:  # some clips may fail FK/length checks in mujoco
            print(f"  clip {mid} skipped: {type(e).__name__}: {e}")
            continue
        obs = tree_map(lambda x: x.to(dev), obs)
        T = obs["state"].shape[0]
        L = min(T - 1, args.max_len)

        # z schedule from next expert states (window-1, as in the tracking eval)
        next_obs = tree_map(lambda x: x[1 : L + 1], obs)
        z = model.project_z(model.backward_map(next_obs)).float()  # [L, d]

        # actor obs at expert states: zero history (limitation, see docstring)
        actor_obs = {
            "state": obs["state"][:L],
            "privileged_state": obs["privileged_state"][:L],
            "last_action": torch.zeros(L, 29, device=dev),
            "history_actor": torch.zeros(L, 372, device=dev),
        }
        a = model.act(actor_obs, z, mean=True)
        if isinstance(a, np.ndarray):
            a = torch.as_tensor(a, device=dev)
        F_out = model.forward_map(actor_obs, z, a).float()  # [P, L, d]
        promise = (F_out * z.unsqueeze(0)).sum(-1).mean(0)  # [L]

        # expert-realized return per t: R_t = sum_{u=t}^{L-1} g^{u-t} B_{u+1}.z_t
        B_next = model.backward_map(next_obs).float()  # [L, d]  (B(s_{u+1}))
        rz = B_next @ z.T  # [L(u), L(t)]: reward of task z_t at step u
        R = torch.zeros(L, device=dev)
        for t in range(L):
            g = GAMMA ** torch.arange(L - t, device=dev, dtype=torch.float32)
            R[t] = (g * rz[t:, t]).sum()
        # normalize to same effective horizon: compare via per-step means
        eff = (1 - GAMMA ** (L - torch.arange(L, device=dev, dtype=torch.float32))) / (1 - GAMMA)
        op = ((promise - R) / eff).mean().item()  # per-step over-promise
        rows.append(dict(motion_id=mid, motion_name=clip.motion_name, emd=clip.emd,
                         over_promise=op,
                         promise_mean=(promise / eff).mean().item(),
                         expert_realized_mean=(R / eff).mean().item(),
                         length=L))
        print(f"  clip {mid:4d} {clip.motion_name[:40]:42s} emd={clip.emd:.2f} OP={op:+.2f}")

    df = pd.DataFrame(rows)
    out = Path(__file__).parent / "regret_clip_validation.csv"
    df.to_csv(out, index=False)

    from scipy.stats import pearsonr, spearmanr

    rho_s, p_s = spearmanr(df.over_promise, df.emd)
    rho_p, p_p = pearsonr(df.over_promise, df.emd)
    print("\n================ RESULTS ================")
    print(f"n = {len(df)} clips")
    print(f"Spearman(over_promise, EMD) = {rho_s:.3f} (p={p_s:.1e})")
    print(f"Pearson (over_promise, EMD) = {rho_p:.3f} (p={p_p:.1e})")
    top = df.nlargest(10, "over_promise")[["motion_name", "emd", "over_promise"]]
    print("\nhighest over-promise clips (the teacher would prioritize):")
    print(top.to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
