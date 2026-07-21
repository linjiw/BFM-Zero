"""Slow LLM teacher: telemetry -> diagnosis -> grounded task proposals.

The LLM never touches gradients or simulator code. Its proposals enter through
the BFM's own encoders:

  reward snippet --(buffer relabel, no sim)--> z   via model.reward_wr_inference
  goal frame     ----------------------------> z   via project_z(B(goal_obs))
  clip/reset directives --------------------> priorities on existing interfaces

This module provides:
  - TelemetryReport: builds the structured capability report from training logs
  - RewardProposal / parse + safe execution sandbox for LLM-written snippets
  - LLMTeacher: the propose -> ground -> validate -> pool loop (model-agnostic:
    `ask` is a callable str -> str so any LLM API or local model plugs in)

Reward snippet contract (what the LLM is asked to write):
    def reward(qpos: np.ndarray, qvel: np.ndarray, action: np.ndarray) -> float
qpos is MuJoCo convention for the G1 freebase: [x y z, qw qx qy qz, 29 joint
angles] (36,), qvel is (35,), action is (29,). Pure numpy, no imports, no I/O.
"""

from __future__ import annotations

import dataclasses
import json
import textwrap
import typing as tp

import numpy as np
import torch

_SNIPPET_FORBIDDEN = ("import", "open(", "exec", "eval", "__", "os.", "sys.", "subprocess")


@dataclasses.dataclass
class RewardProposal:
    name: str
    rationale: str
    code: str                       # the `reward(qpos, qvel, action)` snippet
    z: torch.Tensor | None = None   # filled by grounding
    validation: dict | None = None  # filled by validation rollout


def compile_reward_snippet(code: str) -> tp.Callable[[np.ndarray, np.ndarray, np.ndarray], float]:
    """Compile an LLM-written reward snippet in a restricted namespace.

    Not a security boundary against a hostile model — a guard against accidents
    (file access, imports, runaway loops are caught by the relabel worker's
    timeout). Review proposals before running in shared environments.
    """
    low = code.lower()
    for tok in _SNIPPET_FORBIDDEN:
        if tok in low:
            raise ValueError(f"forbidden token {tok!r} in reward snippet")
    scope: dict = {"np": np, "__builtins__": {"abs": abs, "min": min, "max": max, "float": float, "len": len}}
    exec(compile(code, "<llm_reward>", "exec"), scope)  # noqa: S102
    fn = scope.get("reward")
    if not callable(fn):
        raise ValueError("snippet must define reward(qpos, qvel, action)")
    # smoke-run on zeros so shape errors surface immediately
    out = fn(np.zeros(36), np.zeros(35), np.zeros(29))
    if not np.isfinite(float(out)):
        raise ValueError("reward(0,0,0) is not finite")
    return fn


@torch.inference_mode()
def ground_reward_to_z(
    model,
    reward_fn: tp.Callable,
    qpos: np.ndarray,
    qvel: np.ndarray,
    action: np.ndarray,
    next_obs: tp.Dict[str, torch.Tensor],
    batch_hint: int = 50_000,
) -> tp.Tuple[torch.Tensor, np.ndarray]:
    """Reward snippet -> z via the model's weighted-regression reward inference.

    qpos/qvel/action/next_obs come from the training replay buffer (the same
    pathway reward_inference.py uses); no simulator stepping happens here.
    Returns (z [d], rewards [N]) — rewards are returned for validation scoring.
    """
    n = len(qpos)
    r = np.empty(n, dtype=np.float32)
    for i in range(n):  # cheap analytic rewards; vectorize later if needed
        r[i] = reward_fn(qpos[i], qvel[i], action[i])
    rt = torch.as_tensor(r, device=next(iter(next_obs.values())).device).unsqueeze(-1)
    z = model.reward_wr_inference(next_obs, rt)
    return z.squeeze(0), r


TELEMETRY_TEMPLATE = """\
You are the curriculum teacher for a humanoid behavioral foundation model
(Unitree G1, 29 DoF) trained with unsupervised RL (FB-CPR). You see training
telemetry; your job is to propose tasks that fix capability deficits.

## Tracking performance (per-clip EMD, lower=better; target < 0.75)
Worst clips:
{worst_clips}
Best clips:
{best_clips}
By family (mean EMD): {family_summary}

## Latent-frontier summary (self-consistency regret clusters)
{cluster_summary}

## Your previous proposals and measured outcomes
{history}

## Task
Propose up to {k} NEW reward functions targeting the weakest capabilities.
Rules:
- Pure numpy snippet: def reward(qpos, qvel, action) -> float
- qpos: [x y z, qw qx qy qz, j0..j28]; qvel: [vx vy vz, wx wy wz, dj0..dj28]
- No imports, no loops over trajectories (single-timestep reward), keep it < 20 lines
- Favor behaviors adjacent to (not identical to) failing clips: intermediate
  difficulty, compositions, or under-practiced regimes (e.g. low crouch + turn)
Respond in JSON: [{{"name": ..., "rationale": ..., "code": ...}}]
"""


class LLMTeacher:
    """Propose -> ground -> validate -> pool loop around any text-in/text-out LLM."""

    def __init__(self, ask: tp.Callable[[str], str], model, max_proposals: int = 4):
        self.ask = ask
        self.model = model
        self.max_proposals = max_proposals
        self.history: list[dict] = []
        self.pool: list[RewardProposal] = []

    def build_report(
        self,
        eval_df,                     # pandas frame of the tracking eval CSV (latest timestep)
        cluster_summary: str = "n/a",
    ) -> str:
        worst = eval_df.nlargest(15, "emd")[["motion_name", "emd"]]
        best = eval_df.nsmallest(5, "emd")[["motion_name", "emd"]]
        fam = (
            eval_df.assign(family=eval_df.motion_name.str.extract(r"^([a-zA-Z]+)", expand=False))
            .groupby("family")["emd"].mean().round(2).to_dict()
        )
        hist = "\n".join(
            f"- {h['name']}: grounded={h['grounded']}, rollout_score={h.get('score', 'n/a')}"
            for h in self.history[-10:]
        ) or "(none yet)"
        return TELEMETRY_TEMPLATE.format(
            worst_clips=worst.to_string(index=False),
            best_clips=best.to_string(index=False),
            family_summary=json.dumps(fam),
            cluster_summary=cluster_summary,
            history=hist,
            k=self.max_proposals,
        )

    def propose(self, report: str) -> list[RewardProposal]:
        raw = self.ask(report)
        # tolerate fenced JSON
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].removeprefix("json").strip()
        items = json.loads(raw)
        out = []
        for it in items[: self.max_proposals]:
            out.append(RewardProposal(name=it["name"], rationale=it.get("rationale", ""), code=textwrap.dedent(it["code"])))
        return out

    def ground(self, proposals: list[RewardProposal], buffer_sample: dict) -> list[RewardProposal]:
        """Ground each proposal to a z using a buffer sample dict with keys
        qpos [N,36], qvel [N,35], action [N,29], next_obs {k: [N,·]}."""
        grounded = []
        for p in proposals:
            try:
                fn = compile_reward_snippet(p.code)
                z, r = ground_reward_to_z(
                    self.model, fn, buffer_sample["qpos"], buffer_sample["qvel"],
                    buffer_sample["action"], buffer_sample["next_obs"],
                )
                if not torch.isfinite(z).all() or float(np.std(r)) < 1e-8:
                    raise ValueError("degenerate reward (constant or non-finite)")
                p.z = z
                grounded.append(p)
                self.history.append({"name": p.name, "grounded": True})
            except Exception as e:  # noqa: BLE001 — reject and tell the LLM next round
                self.history.append({"name": p.name, "grounded": False, "error": str(e)[:200]})
        return grounded

    def accept(self, p: RewardProposal, score: float, threshold: float) -> bool:
        """Record a validation rollout score (mean of p's own reward along the
        rollout, z-scored against buffer rewards); pool if above threshold."""
        self.history[-1:] = [{**self.history[-1], "score": round(score, 3)}] if self.history else []
        p.validation = {"score": score}
        if score >= threshold:
            self.pool.append(p)
            return True
        return False

    def pool_zs(self) -> torch.Tensor | None:
        if not self.pool:
            return None
        return torch.stack([p.z for p in self.pool])
