"""SOCRATES: Self-referential Open-ended Curriculum via Regret And TElemetry Steering.

Curriculum learning over the latent task sphere of a forward-backward (FB)
behavioral foundation model (BFM-Zero / FB-CPR family).

Modules:
    regret  — self-consistency regret: promise F(s0,a0,z)·z vs realized
              discounted return under the implicit reward r_z(s) = B(s)·z
    vmf     — von Mises-Fisher mixture on S^{d-1}: weighted EM fit, sampling
    teacher — frontier scoring and latent task-distribution steering
"""

from .regret import RegretEstimator, RolloutRegret
from .vmf import VMFMixture
from .teacher import FastTeacher, FrontierConfig

__all__ = [
    "RegretEstimator",
    "RolloutRegret",
    "VMFMixture",
    "FastTeacher",
    "FrontierConfig",
]
