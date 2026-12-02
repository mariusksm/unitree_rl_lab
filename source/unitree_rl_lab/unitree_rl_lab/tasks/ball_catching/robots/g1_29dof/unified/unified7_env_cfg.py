"""The seventh Unified run as the Unified-7 plan builds it (H-ReACT/analysis/2026-11-24_unified7_plan_v2/, outside
the repository): the Unified config with the plan's work packages switched on.

Every package is a switch that is off in ``RobotEnvCfgUnified`` (task ``...-Unified``: the configuration of chain v2,
which the pilot of 2026-11-24 trained), so each can be checked and switched off on its own. Switched on here so far:

- **K1** observation contract 2 (``obs_contract.py``; spec Section 6.1): the interception point with air drag and only
  for a ball in free flight, the flight flag and the measurement age as actor inputs, five more critic slots, and the
  perception assumed for the live pipeline. It has to be in before the run starts: an actor's input cannot change
  afterwards.
- **K2** the arms are tied to the reference only once the robot has seen the throw; the held end pose lasts 1 s longer.
- **K4** a reward for a first palm contact in which the ball stays with the hands.
- **K6** every clip also left-right mirrored (training only).
- **K8** half of the cycles start in the FixStand pose of the deploy FSM instead of the reference's pose (training
  only).
- **K9** a livelier ball: rebound at low speeds, restitution drawn up to 1.0 (training only).

The play config keeps what an evaluation needs to compare with the pilot and the runs before: the clips, start
poses and ball of the first config. It gets the packages that define the task itself (contract, terminations).
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

import unitree_rl_lab.tasks.ball_catching.mdp as mdp
from unitree_rl_lab.tasks.ball_catching.motion_data import mirror_catch_entry
from unitree_rl_lab.tasks.ball_catching.obs_contract import apply_contract_2, critic_v2

from ..advanced.ball_catch_env_cfg import (
    BOUNCE_THRESHOLD_VELOCITY,
    DEPLOY_STAND_PELVIS_HEIGHT,
    DEPLOY_STAND_POSE,
    START_POSE_NOISE,
)
from .ball_catch_env_cfg import END_HOLD_S, HAND_BODY_NAMES, ObservationsCfg, RobotEnvCfgUnified, RobotPlayEnvCfgUnified

# critic of contract 2 with the reference in its motion slots; kind of episode 0 = with a reference motion
CriticV2Cfg = critic_v2(ObservationsCfg.CriticCfg, kind=0.0, name="CriticV2Cfg", module=__name__)

# ── K2: the waiting phase. The actor sees no reference, so before a throw nothing tells it where the reference holds
#    its arms; it waits in a ready pose of its own (the sixth run: forearms raised, a wrist 0.29 m above the
#    reference's at the 90th percentile), and in the deterministic evaluation 18 % of the episodes ended while waiting
#    because a wrist was more than 0.3 m off (3 % in the training, with action noise). Decision 2 of the plan (Marius, 2026-11-24): a
#    ready pose with raised arms is fine as long as no motor works at its limit (the penalty arm_torque_limit stays).
#    So the arm bodies count in the tracking rewards and in the wrist termination only once a measurement of the
#    flying ball has reached the robot; the termination waits ARM_GRACE_S longer, the time the arms have to come from
#    the ready pose to the reference (its hands start to move 0.34 s after the launch in the median, the robot sees
#    the ball 0.06-0.22 s after it) ──
ARM_BODY_NAMES = [
    f"{side}_{link}" for side in ("left", "right") for link in ("shoulder_roll_link", "elbow_link", "wrist_yaw_link")
]
ARM_GRACE_S = 0.4
# the held end pose 1 s longer: 3.9 % of the confirmed catches of the sixth run were cut off by the clip end
END_HOLD_EXTRA_S = 1.0

# ── K4: the first palm contact. ball_interception pays for hands that move with the ball only once it rests (velocity
#    kernel 1 m/s against 4-5 m/s at the contact); with 3 m/s it pays for giving way before the contact, and
#    palm_contact pays for the 0.25 s from the first palm contact in which the ball stays with the hands. At most
#    0.25 s * weight = 1 per throw, against 10 for the catch bonus: a direction, not a goal of its own ──
INTERCEPTION_STD_VEL = 3.0
PALM_CONTACT = {"weight": 4.0, "std": 2.0, "window_s": 0.25}

# ── K9: a livelier ball. The real ball is not measured and may not be changed (decision 5 of the plan: it counts as
#    rather hard); foam and air balls bounce with 0.4-0.8 on a hard surface. PhysX applies restitution only above the
#    scene's bounce threshold and averages the ball's value with that of the arm link it hits (0-0.5 per shape), so
#    0.2-1.0 on the ball gives 0.1-0.75 at the hands (0.1-0.55 before) ──
BALL_RESTITUTION_RANGE = (0.2, 1.0)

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


def apply_free_arms(cfg):
    """K2: the arm bodies are tied to the reference (tracking rewards, wrist termination) only once the robot has seen
    this throw's ball flying, the termination ``ARM_GRACE_S`` later; the held end pose lasts ``END_HOLD_EXTRA_S``
    longer."""
    gate = {"free_body_names": ARM_BODY_NAMES, "ball_command_name": "ball_throw"}
    for name in ("motion_body_pos", "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel", "motion_hand_pos"):
        getattr(cfg.rewards, name).params.update(gate)
    cfg.terminations.ee_body_pos.params.update({**gate, "grace_s": ARM_GRACE_S})
    cfg.commands.motion.end_hold_s = END_HOLD_S + END_HOLD_EXTRA_S


def apply_soft_contact(cfg):
    """K4: the approach reward pays for hands that move with the ball before the contact (velocity kernel 3 m/s
    instead of 1), and ``palm_contact`` for a first palm contact in which the ball stays with the hands."""
    cfg.rewards.ball_interception.params["std_vel"] = INTERCEPTION_STD_VEL
    cfg.rewards.palm_contact = RewTerm(
        func=mdp.palm_contact_velocity_match,
        weight=PALM_CONTACT["weight"],
        params={
            "command_name": "ball_throw",
            "std": PALM_CONTACT["std"],
            "window_s": PALM_CONTACT["window_s"],
            "asset_cfg": SceneEntityCfg("robot", body_names=HAND_BODY_NAMES),
        },
    )


def apply_lively_ball(cfg):
    """K9: the ball rebounds at low speeds too (bounce threshold 0.1 m/s as in Advanced-B, PhysX's default is 0.5),
    and its restitution is drawn up to ``BALL_RESTITUTION_RANGE``."""
    cfg.sim.physx.bounce_threshold_velocity = BOUNCE_THRESHOLD_VELOCITY
    cfg.events.ball_physics.params["restitution_range"] = BALL_RESTITUTION_RANGE


def apply_unified7(cfg, training: bool):
    """Switch on the work packages of the plan that are built, on a Unified config. ``training``: also those that only
    change what is trained on (clips, start poses, the ball's liveliness); the play config leaves them out."""
    if training:
        apply_mirrored_clips(cfg)  # K6
        apply_fixstand_starts(cfg)  # K8
        apply_lively_ball(cfg)  # K9
    apply_free_arms(cfg)  # K2
    apply_soft_contact(cfg)  # K4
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
