# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = ""
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.005 until 2026-10-29: it drove the action std to 0.8, where the third Unified run collapsed twice
        # (catches 56 % -> 0 % around iterations 8000 and 9000) and recovered at std 0.64 after each collapse
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CappedPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with the schedules of ``capped_ppo.CappedPPO`` (both off by default, which gives plain PPO)."""

    class_name: str = "unitree_rl_lab.tasks.ball_catching.agents.capped_ppo:CappedPPO"
    std_cap: list[tuple[int, float]] | None = None
    """Upper bound of the action std as (iteration, bound) points: none before the first point, linear between two
    points, the last bound from the last point on."""
    entropy_schedule: list[tuple[int, float]] | None = None
    """Entropy coefficient as (iteration, value) points, same reading; before the first point ``entropy_coef``."""


STD_CAP = 0.6  # the sixth Unified run ended at 0.25-0.39 per joint, its wrist pitch and yaw joints at 0.57-0.60
STD_CAP_FROM_ITERATION = 2000  # the std starts at 1.0; the sixth run's mean was down to 0.34 by then


@configclass
class Unified7PPORunnerCfg(BasePPORunnerCfg):
    """The seventh Unified run (K7 of the Unified-7 plan): the PPO values of the runs before, with the action std
    bounded at 0.6 from iteration 2000 on. The third run collapsed twice with the std at 0.8 (pitfall 29); the lower
    entropy bonus since has kept it down, the bound makes sure of it."""

    algorithm = CappedPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        std_cap=[(STD_CAP_FROM_ITERATION, STD_CAP)],
    )


# Fine-tuning from another task's checkpoint is configured on the command line, not here:
# init_noise_std only initializes the std parameter, which --resume overwrites with the
# checkpoint's value. Use: --resume --resume_experiment <exp> --load_run <run> --finetune [--finetune_std 0.2]


@configclass
class AnchoredPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with the fine-tuning safeguards of ``anchored_ppo.AnchoredPPO`` (all off by default)."""

    class_name: str = "unitree_rl_lab.tasks.ball_catching.agents.anchored_ppo:AnchoredPPO"
    actor_learning_rate: float | None = None
    """Actor learning rate; ``learning_rate`` is then the critic's. None: one rate for both."""
    actor_lr_warmup_iterations: int = 0
    """Iterations after the critic warm-up over which the actor rate ramps up linearly from 0."""
    critic_warmup_iterations: int = 0
    """Iterations at the start in which only the critic learns (the actor keeps the loaded weights)."""
    anchor_kl_coef: float = 0.0
    """Weight of KL(anchor || actor), the anchor being the actor at the first update (the loaded one)."""
    anchor_kl_final_coef: float = 0.0
    anchor_kl_decay_iterations: int = 0
    masked_anchor_coef: float = 0.0
    """Weight of the masked anchor (Advanced-S): in the samples flagged by the observation group
    ``masked_anchor_flag_group``, KL(anchor(observation with the ball masked) || actor) instead of the plain anchor."""
    masked_anchor_flag_group: str | None = None
    masked_anchor_obs_group: str = "policy"
    masked_anchor_indices: list[int] | None = None
    """Indices of the ball terms within ``masked_anchor_obs_group``; filled in by train.py."""
    """Iterations after the critic warm-up over which the anchor weight falls linearly to its final value."""
    anchor_joint_weights: dict[str, float] | None = None
    """Per-joint weights of the anchor KL (joint-name regex -> weight, first match wins, other joints 1). None: plain
    KL over all action dimensions."""
    anchor_joint_names: list[str] | None = None
    """Joints of the action dimensions in order; filled in by train.py from the action term."""
    max_std: float | None = None
    """Upper bound of the action std, applied after every update."""


ADVANCED_PPO = dict(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.0,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,  # critic
    schedule="adaptive",  # actor: KL guard only, never above actor_learning_rate
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
    actor_learning_rate=1.0e-4,
    actor_lr_warmup_iterations=100,
    critic_warmup_iterations=100,
    anchor_kl_coef=1.0,
    anchor_kl_final_coef=0.1,
    anchor_kl_decay_iterations=3000,
    max_std=0.6,
)


@configclass
class AdvancedPPORunnerCfg(BasePPORunnerCfg):
    """Stage B (Advanced tasks): fine-tunes a stage-A actor, started with
    ``--resume --resume_experiment <exp> --load_run <run> --checkpoint model_<N>.pt --finetune``. The std stays the
    loaded one (Unified, sixth run: 0.25-0.39, the wrist pitch and yaw joints 0.57-0.60). Analysis and sources:
    H-ReACT/analysis/2026-11-03_phase2_analyse/ (outside the repository).

    - The critic learns alone for 100 iterations, then the actor rate ramps up to 1e-4 over 100 iterations (10x below
      training from scratch; fixed, with the KL guard of ``AnchoredPPO`` only lowering it).
    - KL to the stage-A actor with weight 1.0, falling to 0.1 over 3000 iterations; it replaces the entropy bonus
      (as in VPT): stays close to stage A where the task does not ask for a change.
    - The std is capped at 0.6 (Andy's cap), just above the largest one of the sixth Unified run, so none is cut at
      the start.
    """

    max_iterations = 4000
    algorithm = AnchoredPpoAlgorithmCfg(**ADVANCED_PPO)


# arm joints with a weak anchor (A2 on): a visible change of the arm pose is a large KL for the wrists (0.075 rad per
# action unit), and the full anchor held Advanced-A's pressed hands
ARM_ANCHOR_WEIGHTS = {r".*_shoulder_.*": 0.1, r".*_elbow_joint": 0.1, r".*_wrist_.*": 0.1}


@configclass
class AdvancedArmAnchorPPORunnerCfg(AdvancedPPORunnerCfg):
    """Advanced stages after A (A2, B to E): as ``AdvancedPPORunnerCfg``, with the anchor on the arm joints at 10 %."""

    algorithm = AnchoredPpoAlgorithmCfg(**ADVANCED_PPO, anchor_joint_weights=dict(ARM_ANCHOR_WEIGHTS))


@configclass
class AdvancedSPPORunnerCfg(AdvancedArmAnchorPPORunnerCfg):
    """Advanced-S: the anchor falls to 0.1 within 500 iterations after the warm-up instead of 3000. S has to change the
    legs' behaviour where E falls (a ball visible before the throw or on the floor), and with the slow decay the full
    leg anchor held E's behaviour: no fewer falls in 500 iterations after the warm-up (first run, 2026-11-20). The
    stages before also gained mostly in their last 1000 iterations, once the anchor was low."""

    algorithm = AnchoredPpoAlgorithmCfg(
        **{**ADVANCED_PPO, "anchor_kl_decay_iterations": 500},
        anchor_joint_weights=dict(ARM_ANCHOR_WEIGHTS),
        # third run (2026-11-20): a ball in view that is not in play is answered like no ball (spec pitfall 41)
        masked_anchor_coef=1.0,
        masked_anchor_flag_group="anchor_mask",
    )


@configclass
class V2PPORunnerCfg(AdvancedSPPORunnerCfg):
    """Chain v2 (V2-A to V2-E): as Advanced-S, the arm anchor at 10 % and the anchor down to 0.1 within 500 iterations
    after the warm-up; 4000 iterations per stage."""


@configclass
class AdvancedA2PPORunnerCfg(AdvancedArmAnchorPPORunnerCfg):
    """Advanced-A2: 2000 iterations (a narrow fix of the arm load; the weak arm anchor lets it act from the start)."""

    max_iterations = 2000
