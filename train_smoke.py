# Smoke test for BFM-Zero training: same agent/env config as
# humanoidverse.train.train_bfm_zero(), scaled down so it boots quickly and
# fits in a few GB of VRAM. Verifies Isaac Sim launch, expert data loading,
# rollout collection, agent updates, and checkpointing end-to-end.
#
# Run with:  OMNI_KIT_ACCEPT_EULA=YES uv run python train_smoke.py

from humanoidverse.train import TrainConfig
from humanoidverse.agents.envs.humanoidverse_isaac import HumanoidVerseIsaacConfig
from humanoidverse.agents.fb_cpr_aux.agent import FBcprAuxAgentConfig, FBcprAuxAgentTrainConfig
from humanoidverse.agents.fb_cpr_aux.model import FBcprAuxModelArchiConfig, FBcprAuxModelConfig
from humanoidverse.agents.nn_models import (
    ActorArchiConfig,
    BackwardArchiConfig,
    DiscriminatorArchiConfig,
    ForwardArchiConfig,
    RewardNormalizerConfig,
)
from humanoidverse.agents.nn_filters import DictInputFilterConfig
from humanoidverse.agents.normalizers import BatchNormNormalizerConfig, ObsNormalizerConfig

NUM_ENVS = 16

# Smoke-sized networks: the real config (hidden_dim=2048, 6 layers) needs
# several GB of VRAM; these validate the same code paths at a fraction of it.
HID = 256
LAYERS = 2

cfg = TrainConfig(
    name="TrainConfig",
    agent=FBcprAuxAgentConfig(
        name="FBcprAuxAgent",
        model=FBcprAuxModelConfig(
            name="FBcprAuxModel",
            device="cuda",
            archi=FBcprAuxModelArchiConfig(
                name="FBcprAuxModelArchiConfig",
                z_dim=256,
                norm_z=True,
                f=ForwardArchiConfig(name="ForwardArchi", hidden_dim=HID, model="residual", hidden_layers=LAYERS, embedding_layers=2, num_parallel=2, ensemble_mode="batch", input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "privileged_state", "last_action", "history_actor"])),
                b=BackwardArchiConfig(name="BackwardArchi", hidden_dim=256, hidden_layers=1, norm=True, input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "privileged_state"])),
                actor=ActorArchiConfig(name="actor", model="residual", hidden_dim=HID, hidden_layers=LAYERS, embedding_layers=2, input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "last_action", "history_actor"])),
                critic=ForwardArchiConfig(name="ForwardArchi", hidden_dim=HID, model="residual", hidden_layers=LAYERS, embedding_layers=2, num_parallel=2, ensemble_mode="batch", input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "privileged_state", "last_action", "history_actor"])),
                discriminator=DiscriminatorArchiConfig(name="DiscriminatorArchi", hidden_dim=HID, hidden_layers=LAYERS, input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "privileged_state"])),
                aux_critic=ForwardArchiConfig(name="ForwardArchi", hidden_dim=HID, model="residual", hidden_layers=LAYERS, embedding_layers=2, num_parallel=2, ensemble_mode="batch", input_filter=DictInputFilterConfig(name="DictInputFilterConfig", key=["state", "privileged_state", "last_action", "history_actor"])),
            ),
            obs_normalizer=ObsNormalizerConfig(
                name="ObsNormalizerConfig",
                normalizers={
                    "state": BatchNormNormalizerConfig(name="BatchNormNormalizerConfig", momentum=0.01),
                    "privileged_state": BatchNormNormalizerConfig(name="BatchNormNormalizerConfig", momentum=0.01),
                    "last_action": BatchNormNormalizerConfig(name="BatchNormNormalizerConfig", momentum=0.01),
                    "history_actor": BatchNormNormalizerConfig(name="BatchNormNormalizerConfig", momentum=0.01),
                },
                allow_mismatching_keys=True,
            ),
            inference_batch_size=50000,
            seq_length=8,
            actor_std=0.05,
            amp=False,
            norm_aux_reward=RewardNormalizerConfig(name="RewardNormalizer", translate=False, scale=True),
        ),
        train=FBcprAuxAgentTrainConfig(
            name="FBcprAuxAgentTrainConfig",
            lr_f=0.0003,
            lr_b=1e-05,
            lr_actor=0.0003,
            weight_decay=0.0,
            clip_grad_norm=0.0,
            fb_target_tau=0.01,
            ortho_coef=100.0,
            train_goal_ratio=0.2,
            fb_pessimism_penalty=0.0,
            actor_pessimism_penalty=0.5,
            stddev_clip=0.3,
            q_loss_coef=0.0,
            batch_size=256,  # smoke: down from 1024
            discount=0.98,
            use_mix_rollout=True,
            update_z_every_step=100,
            z_buffer_size=8192,
            rollout_expert_trajectories=True,
            rollout_expert_trajectories_length=250,
            rollout_expert_trajectories_percentage=0.5,
            lr_discriminator=1e-05,
            lr_critic=0.0003,
            critic_target_tau=0.005,
            critic_pessimism_penalty=0.5,
            reg_coeff=0.05,
            scale_reg=True,
            expert_asm_ratio=0.6,
            relabel_ratio=0.8,
            grad_penalty_discriminator=10.0,
            weight_decay_discriminator=0.0,
            lr_aux_critic=0.0003,
            reg_coeff_aux=0.02,
            aux_critic_pessimism_penalty=0.5,
        ),
        aux_rewards=["penalty_torques", "penalty_action_rate", "limits_dof_pos", "limits_torque", "penalty_undesired_contact", "penalty_feet_ori", "penalty_ankle_roll", "penalty_slippage"],
        aux_rewards_scaling={"penalty_action_rate": -0.1, "penalty_feet_ori": -0.4, "penalty_ankle_roll": -4.0, "limits_dof_pos": -10.0, "penalty_slippage": -2.0, "penalty_undesired_contact": -1.0, "penalty_torques": 0.0, "limits_torque": 0.0},
        cudagraphs=False,
        compile=False,  # smoke: skip torch.compile for fast startup
    ),
    motions="",
    motions_root="",
    env=HumanoidVerseIsaacConfig(
        name="humanoidverse_isaac",
        device="cuda:0",
        # smoke: 16-clip subset of lafan_29dof_10s-clipped.pkl — the full 862
        # clips get loaded onto the GPU by motion_lib and won't fit alongside
        # other jobs on this shared A10G
        lafan_tail_path="humanoidverse/data/lafan_29dof_smoke16.pkl",
        enable_cameras=False,
        camera_render_save_dir="isaac_videos",
        max_episode_length_s=None,
        disable_obs_noise=False,
        disable_domain_randomization=False,
        relative_config_path="exp/bfm_zero/bfm_zero",
        include_last_action=True,
        hydra_overrides=["robot=g1/g1_29dof_hard_waist", "robot.control.action_scale=0.25", "robot.control.action_clip_value=5.0", "robot.control.normalize_action_to=5.0", "env.config.lie_down_init=True", "env.config.lie_down_init_prob=0.3"],
        context_length=None,
        include_dr_info=False,
        included_dr_obs_names=None,
        include_history_actor=True,
        include_history_noaction=False,
        make_config_g1env_compatible=False,
        root_height_obs=True,
    ),
    work_dir="results/smoke_test",
    seed=4728,
    online_parallel_envs=NUM_ENVS,
    log_every_updates=NUM_ENVS * 20,
    num_env_steps=NUM_ENVS * 100,  # 100 loop iterations
    update_agent_every=NUM_ENVS * 10,
    num_seed_steps=NUM_ENVS * 20,
    num_agent_updates=2,
    checkpoint_every_steps=NUM_ENVS * 80,  # checkpoint once near the end
    checkpoint_buffer=False,
    prioritization=False,  # requires tracking eval; disabled for smoke
    use_trajectory_buffer=True,
    buffer_size=NUM_ENVS * 2000,
    use_wandb=False,
    load_isaac_expert_data=True,
    # buffer must live on the model device: expert-slicer samples are fed
    # straight into backward_map without a .to(device) (agents/fb/agent.py)
    buffer_device="cuda",
    disable_tqdm=True,
    evaluations=[],  # smoke: skip tracking eval
    eval_every_steps=10**9,
    tags={},
)

if __name__ == "__main__":
    workspace = cfg.build()
    workspace.train()
    print("SMOKE TEST PASSED: training loop + checkpoint completed")
