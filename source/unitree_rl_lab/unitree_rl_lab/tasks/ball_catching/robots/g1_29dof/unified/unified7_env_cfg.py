"""The seventh Unified run as the Unified-7 plan builds it (H-ReACT/analysis/2026-11-24_unified7_plan_v2/, outside
the repository): the Unified config with the plan's work packages switched on.

Every package is a switch that is off in ``RobotEnvCfgUnified`` (task ``...-Unified``: the configuration of chain v2,
which the pilot of 2026-11-24 trained), so each can be checked and switched off on its own. Switched on here so far:

- **K1** observation contract 2 (``obs_contract.py``; spec Section 6.1): the interception point with air drag and only
  for a ball in free flight, the flight flag and the measurement age as actor inputs, five more critic slots, and the
  perception assumed for the live pipeline. It has to be in before the run starts: an actor's input cannot change
  afterwards.
- **K6** every clip also left-right mirrored (training only).
- **K8** half of the cycles start in the FixStand pose of the deploy FSM instead of the reference's pose (training
  only).

The play config keeps what an evaluation needs to compare with the pilot and the runs before: the clips and start
poses of the first config. It gets the packages that define the task itself (contract, terminations).
"""

from unitree_rl_lab.tasks.ball_catching.motion_data import mirror_catch_entry
from unitree_rl_lab.tasks.ball_catching.obs_contract import apply_contract_2, critic_v2

from ..advanced.ball_catch_env_cfg import DEPLOY_STAND_PELVIS_HEIGHT, DEPLOY_STAND_POSE, START_POSE_NOISE
from .ball_catch_env_cfg import ObservationsCfg, RobotEnvCfgUnified, RobotPlayEnvCfgUnified

# critic of contract 2 with the reference in its motion slots; kind of episode 0 = with a reference motion
CriticV2Cfg = critic_v2(ObservationsCfg.CriticCfg, kind=0.0, name="CriticV2Cfg", module=__name__)

# ── K8: share of the cycles that start in the FixStand pose. On the robot the policy takes over from FixStand, and the
#    continuation of the plan trains that hand-over; half of the starts here prepare it at almost no cost ──
FIXSTAND_START_PROB = 0.5


def apply_mirrored_clips(cfg):
    """K6: every clip a second time, mirrored left-right, with its catch data (``motion_data.mirror_clip``, in memory).
    The robot turned 6-11 degrees to the left while waiting, and the clips' hold point lies 3.4 cm left of the pelvis
    on average; with the mirrored copies the data has no side (mean hold point 0.0 cm). Every per-clip list doubles."""
    motion, ball = cfg.commands.motion, cfg.commands.ball_throw
    count = len(motion.motion_files)
    motion.motion_files = list(motion.motion_files) * 2
    motion.motion_mirrored = [False] * count + [True] * count
    if motion.hold_from_s is not None:
        motion.hold_from_s = list(motion.hold_from_s) * 2
    if motion.latest_start_s is not None:
        motion.latest_start_s = list(motion.latest_start_s) * 2
    if ball.catch_data is not None:
        ball.catch_data = list(ball.catch_data) + [mirror_catch_entry(entry) for entry in ball.catch_data]


def apply_fixstand_starts(cfg):
    """K8: ``FIXSTAND_START_PROB`` of the cycles start in the deploy FSM's FixStand pose (plus noise) at the
    reference's place and heading, instead of in the reference's pose of the start frame."""
    motion = cfg.commands.motion
    motion.start_pose = dict(DEPLOY_STAND_POSE)
    motion.start_pose_prob = FIXSTAND_START_PROB
    motion.start_pose_noise = START_POSE_NOISE
    motion.start_pose_root_height = DEPLOY_STAND_PELVIS_HEIGHT


def apply_unified7(cfg, training: bool):
    """Switch on the work packages of the plan that are built, on a Unified config. ``training``: also those that only
    change what is trained on (clips, start poses); the play config leaves them out."""
    if training:
        apply_mirrored_clips(cfg)  # K6
        apply_fixstand_starts(cfg)  # K8
    apply_contract_2(cfg, CriticV2Cfg)  # K1


class Unified7EnvCfg(RobotEnvCfgUnified):
    """Training config of the seventh Unified run (task ``Unitree-G1-29dof-BallCatch-Unified7``)."""

    def __post_init__(self):
        super().__post_init__()
        apply_unified7(self, training=True)


class Unified7PlayEnvCfg(RobotPlayEnvCfgUnified):
    """Evaluated as Unified before (a lost ball ends the episode, nothing reported before the launch; the flags of
    ``eval_catch.py`` change that), on the clips and start poses of the first config."""

    def __post_init__(self):
        super().__post_init__()
        apply_unified7(self, training=False)
