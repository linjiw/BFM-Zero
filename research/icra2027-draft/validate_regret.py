"""Go/no-go validation of self-consistency regret on the official BFM-Zero checkpoint.

Stage 1 (this script, no simulator): from the released 25GB training buffer,
extract constant-z rollout segments (the mix-rollout prompts, refreshed every
100 steps), and for each segment compute
    promise   = mean_k F_k(s0, a0, z) . z
    realized  = sum_t gamma^t B(s_{t+1}) . z  (+ gamma^H bootstrap tail)
    regret    = promise - realized
    u         = ensemble disagreement of the promise

Checks:
  C1  Estimator sanity: promise and realized live on the same scale; regret is
      centered near zero on-distribution (the FB TD loss enforces exactly this
      consistency on the training distribution) with informative spread.
  C2  Bootstrap validity: realized-with-tail is much closer to promise than the
      truncated sum alone.
  C3  Gate signal: |regret| increases with ensemble disagreement u (Spearman).
  C4  Covariance correction: E[B B^T] close to I (orthonormality reg working),
      correction changes realized returns only mildly.

Usage:
  uv run python research/icra2027-draft/validate_regret.py [--envs 96] [--device cpu]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humanoidverse.agents.load_utils import load_model_from_checkpoint_dir  # noqa: E402
from socrates.regret import empirical_B_cov_inv, ensemble_promise  # noqa: E402

CKPT = REPO / "research/checkpoint_official/checkpoint"
BUFFER = CKPT / "buffers/train/buffer.hdf5"
GAMMA = 0.98
SEG_LEN = 100  # update_z_every_step in the released config


def load_segments(n_envs: int, seed: int = 0):
    """Extract constant-z segments from a random subset of env columns.

    Returns list of dicts with obs (state/priv/last_action/history), action,
    z, next-state obs sequence for B, and a validity horizon.
    """
    import h5py

    f = h5py.File(BUFFER, "r")
    idx = 1250  # write head from config.json; rows [idx, idx+...) are oldest
    T = f["z"].shape[0]
    n_total = f["z"].shape[1]
    rng = np.random.default_rng(seed)
    cols = np.sort(rng.choice(n_total, size=n_envs, replace=False))

    z_all = f["z"][:, cols, :]  # [T, E, 256]
    trunc = f["truncated"][:, cols, 0].astype(bool)
    sc = f["step_count"][:, cols, 0, 0]

    # reorder time so the buffer ring is chronological
    order = np.concatenate([np.arange(idx, T), np.arange(0, idx)])
    z_all, trunc, sc = z_all[order], trunc[order], sc[order]

    segments = []
    for e in range(n_envs):
        z_col = z_all[:, e]
        # boundaries where z changes (constant-z runs) or episode truncates
        dz = np.abs(np.diff(z_col, axis=0)).max(axis=1)
        change = np.where((dz > 1e-6) | trunc[:-1, e])[0] + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(z_col)]])
        for s, t in zip(starts, ends):
            L = t - s
            if L < SEG_LEN:  # want full segments (mix rollouts, not tracking)
                continue
            # step_count must increase by 1 within the segment (no hidden reset)
            if not np.all(np.diff(sc[s : s + SEG_LEN, e]) == 1):
                continue
            segments.append((e, s))
    obs_keys = ["state", "privileged_state", "last_action", "history_actor"]
    out = []
    for e, s in segments:
        c = cols[e]
        seg = {
            "z": torch.as_tensor(z_all[s, list(cols).index(c) if False else e], dtype=torch.float32),
        }
        # hdf5 fancy-read per segment: rows order[s : s+SEG_LEN+1]
        rows = order[s : s + SEG_LEN + 1]
        # contiguity in raw file space is broken at the ring seam; read row-wise ranges
        for k in obs_keys:
            out_k = np.empty((SEG_LEN + 1,) + f[f"observation-{k}"].shape[2:], dtype=np.float32)
            # rows is monotonically increasing except across the seam; split
            splits = np.split(np.arange(len(rows)), np.where(np.diff(rows) != 1)[0] + 1)
            for sp in splits:
                out_k[sp] = f[f"observation-{k}"][rows[sp[0]] : rows[sp[-1]] + 1, c]
            seg[k] = torch.as_tensor(out_k)
        act = np.empty((SEG_LEN + 1, f["action"].shape[2]), dtype=np.float32)
        splits = np.split(np.arange(len(rows)), np.where(np.diff(rows) != 1)[0] + 1)
        for sp in splits:
            act[sp] = f["action"][rows[sp[0]] : rows[sp[-1]] + 1, c]
        seg["action"] = torch.as_tensor(act)
        out.append(seg)
    f.close()
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-segments", type=int, default=400)
    args = ap.parse_args()
    dev = torch.device(args.device)

    print("loading model ...")
    model = load_model_from_checkpoint_dir(CKPT, device=str(dev))
    model.train(False)

    print("extracting segments ...")
    segs = load_segments(args.envs)
    print(f"  {len(segs)} constant-z segments of length {SEG_LEN}")
    if len(segs) > args.max_segments:
        segs = segs[: args.max_segments]

    obs_keys = ["state", "privileged_state", "last_action", "history_actor"]

    def obs_at(seg, t):
        return {k: seg[k][t : t + 1].to(dev) for k in obs_keys}

    def obs_batch(seg, t0, t1):
        return {k: seg[k][t0:t1].to(dev) for k in obs_keys}

    # ---- covariance of B over buffer states (C4) ----
    print("estimating Sigma_B ...")
    B_samples = []
    for seg in segs[:100]:
        B_samples.append(model.backward_map(obs_batch(seg, 0, SEG_LEN + 1)).float().cpu())
    B_all = torch.cat(B_samples)
    d = B_all.shape[1]
    cov = B_all.T @ B_all / len(B_all)
    eye_dist = torch.linalg.matrix_norm(cov - torch.eye(d)) / torch.linalg.matrix_norm(torch.eye(d))
    eigs = torch.linalg.eigvalsh(cov)
    print(f"  ||Sigma_B - I||_F / ||I||_F = {eye_dist:.3f}; eig range [{eigs.min():.3f}, {eigs.max():.3f}]")
    cov_inv = empirical_B_cov_inv(B_all)

    # ---- per-segment promise / realized / regret ----
    print("computing regret ...")
    rows = []
    for seg in segs:
        z = seg["z"].to(dev).unsqueeze(0)  # [1, d]
        # promise at segment start with the action actually taken
        F0 = model.forward_map(obs_at(seg, 0), z, seg["action"][0:1].to(dev))  # [P,1,d]
        promise, disagree = ensemble_promise(F0.float(), z.float())
        # B over next states s_1..s_H
        Bn = model.backward_map(obs_batch(seg, 1, SEG_LEN + 1)).float()  # [H, d]
        disc = GAMMA ** torch.arange(SEG_LEN, dtype=torch.float32, device=dev)
        r_plain = (Bn @ z.squeeze(0).float())
        r_corr = (Bn @ (cov_inv.to(dev) @ z.squeeze(0).float()))
        realized_trunc = (disc * r_plain).sum()
        realized_corr = (disc * r_corr).sum()
        # bootstrap tail at t = H with the recorded action
        FH = model.forward_map(obs_at(seg, SEG_LEN), z, seg["action"][SEG_LEN : SEG_LEN + 1].to(dev))
        tail, _ = ensemble_promise(FH.float(), z.float())
        realized_boot = realized_trunc + (GAMMA ** SEG_LEN) * tail.squeeze(0)
        rows.append(
            dict(
                promise=promise.item(),
                disagree=disagree.item(),
                realized_trunc=realized_trunc.item(),
                realized_boot=realized_boot.item(),
                realized_corr_boot=(realized_corr + (GAMMA ** SEG_LEN) * tail.squeeze(0)).item(),
            )
        )
    import pandas as pd

    df = pd.DataFrame(rows)
    df["regret"] = df.promise - df.realized_boot
    df["regret_trunc"] = df.promise - df.realized_trunc
    df["regret_corr"] = df.promise - df.realized_corr_boot

    print("\n================ RESULTS ================")
    print(df[["promise", "realized_boot", "realized_trunc", "regret", "regret_corr", "disagree"]].describe().round(3))

    # C1: same scale, centered
    scale_ratio = df.realized_boot.std() / max(df.promise.std(), 1e-9)
    print(f"\nC1 scale ratio std(realized)/std(promise) = {scale_ratio:.2f}  (want O(1))")
    print(f"C1 median regret = {df.regret.median():.3f}, IQR = {df.regret.quantile(0.75)-df.regret.quantile(0.25):.3f}")
    corr_pr = df.promise.corr(df.realized_boot)
    print(f"C1 corr(promise, realized) = {corr_pr:.3f}  (want strongly positive)")

    # C2: bootstrap reduces gap
    gap_boot = (df.promise - df.realized_boot).abs().median()
    gap_trunc = (df.promise - df.realized_trunc).abs().median()
    print(f"C2 median |gap|: bootstrapped {gap_boot:.3f} vs truncated {gap_trunc:.3f} (want boot < trunc)")

    # C3: |regret| vs disagreement
    from scipy.stats import spearmanr

    rho, p = spearmanr(df.disagree, df.regret.abs())
    print(f"C3 Spearman(|regret|, disagreement) = {rho:.3f} (p={p:.1e})  (want > 0)")

    # C4: covariance correction effect
    delta = (df.regret - df.regret_corr).abs().median()
    print(f"C4 median |regret - regret_corr| = {delta:.3f}  (small => ortho reg healthy)")

    out = Path(__file__).parent / "regret_validation_results.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved per-segment results to {out}")


if __name__ == "__main__":
    main()
