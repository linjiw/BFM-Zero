# SOCRATES-enabled smoke test: same scaled-down config as train_smoke.py plus
# the latent-curriculum hook, scaled so the teacher fits and steers within the
# short run (validation gate V-3/V-4 in socrates/docs/design-integration.md).
#
# Run with:  OMNI_KIT_ACCEPT_EULA=YES uv run python train_smoke_socrates.py

from socrates.integration import SocratesRunConfig
from train_smoke import cfg

cfg = cfg.model_copy(
    update=dict(
        work_dir="results/smoke_socrates",
        num_env_steps=cfg.online_parallel_envs * 400,     # 400 iterations
        num_seed_steps=cfg.online_parallel_envs * 10,
        update_agent_every=cfg.online_parallel_envs * 10,
        checkpoint_every_steps=cfg.online_parallel_envs * 380,
        log_every_updates=cfg.online_parallel_envs * 50,
        socrates=SocratesRunConfig(
            min_seg_len=20,                                # segments end every ~100 steps
            refit_every_env_steps=cfg.online_parallel_envs * 60,
            n_components=4,
            archive_size=4096,
            pool_size=1024,
            steer_rollouts=True,
        ),
    )
)

if __name__ == "__main__":
    workspace = cfg.build()
    workspace.train()
    print("SOCRATES SMOKE TEST PASSED: training loop + teacher + checkpoint completed")
