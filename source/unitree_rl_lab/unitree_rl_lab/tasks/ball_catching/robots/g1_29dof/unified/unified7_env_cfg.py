"""The seventh Unified run as the Unified-7 plan builds it (H-ReACT/analysis/2026-11-24_unified7_plan_v2/, outside
the repository): the Unified config with the plan's work packages switched on.

Every package is a switch that is off in ``RobotEnvCfgUnified`` (task ``...-Unified``: the configuration of chain v2,
which the pilot of 2026-11-24 trained), so each can be checked and switched off on its own. Switched on here so far:

- **K1** observation contract 2 (``obs_contract.py``; spec Section 6.1): the interception point with air drag and only
  for a ball in free flight, the flight flag and the measurement age as actor inputs, five more critic slots, and the
  perception assumed for the live pipeline. It has to be in before the run starts: an actor's input cannot change
  afterwards.
- **K2** the arms are tied to the reference only once the robot has seen the throw; the held end pose lasts 1 s longer.
- **K3** the ball that is not in play: the thrower's wind-up before a reported throw and no gap at its release;
  in training also 15 % of the throws beyond reach in three directions, with the reference standing, and a ball that
  bounces on the floor.
- **K4** a reward for a first palm contact in which the ball stays with the hands.
- **K5** the difficulty of throws and perception rises with success instead of with the training steps, and its
  state is saved with the checkpoints (training only).
- **K6** every clip also left-right mirrored (training only).
- **K8** half of the cycles start in the FixStand pose of the deploy FSM instead of the reference's pose (training
  only).
- **K9** a livelier ball: rebound at low speeds, restitution drawn up to 1.0 (training only).

The play config keeps what an evaluation needs to compare with the pilot and the runs before: the clips, start
poses and ball of the first config. It gets the packages that define the task itself (contract, terminations).
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import unitree_rl_lab.tasks.ball_catching.mdp as mdp
from unitree_rl_lab.tasks.ball_catching.motion_data import ball_file_for, mirror_catch_entry, windup_paths
from unitree_rl_lab.tasks.ball_catching.obs_contract import apply_contract_2, critic_v2

from ..advanced.ball_catch_env_cfg import (
    BOUNCE_THRESHOLD_VELOCITY,
    DEPLOY_STAND_PELVIS_HEIGHT,
    DEPLOY_STAND_POSE,
    START_POSE_NOISE,
)
from ..phase1.ball_catch_env_cfg import BALL_DATA_DIR, MOTION_FILES
from .ball_catch_env_cfg import (
    END_HOLD_S,
    CurriculumCfg,
    FEET_BODY_NAMES,
    HAND_BODY_NAMES,
    POST_LOSS_S,
    ObservationsCfg,
    RobotEnvCfgUnified,
    RobotPlayEnvCfgUnified,
)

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

# ── K3: the ball that is not in play. E answered every ball in view like a throw and fell (pitfalls 39, 40); the first
#    config of this run already reports the ball in the thrower's hand in half of the cycles and leaves the lost ball
#    in view in half of them. What it does not have:
#    - the wind-up: in the recordings the hand rests 0.4 m behind and 0.2 m below the release point and swings the
#      ball into it within 0.2 s, at 4.6 m/s over the last control step (87 takes); the reported ball follows such a
#      path, and a ball that was tracked in the hand stays tracked through the release;
#    - throws beyond reach in every direction, 15 % of the cycles, a third each, seen from the robot at the launch:
#      to either side (0.7-1.0 m from the root; E caught 2 % beyond 0.8 m and fell after 92 % of the throws beyond
#      0.7 m), short (the ball meets the floor 0.6-1.2 m in front of the root when it was due at the hands) and over
#      the head (it passes 0.4-0.9 m behind the root at 1.9-2.5 m; the palms reach 1.57 m). In such a cycle the
#      reference keeps standing and the throw is not in play: nothing pays for reaching it, and its loss ends the
#      episode as a truncation. The band 0.45-0.7 m to the side, where it is unclear whether to catch, is left to the
#      continuation;
#    - a ball that bounces on the floor: the ground kept its restitution at 0 (terrain material, combined by
#      multiplication), so a lost ball lay still at once. With FLOOR_RESTITUTION a ball rebounds from the floor with
#      that share of its own restitution (0.16-0.8 with K9); the feet get no restitution, or they would bounce too ──
_BALL_FILES = [f for f in (ball_file_for(clip, BALL_DATA_DIR) for clip in MOTION_FILES) if f]
WINDUP_PATHS = windup_paths(_BALL_FILES) or None  # None without recordings: the reported ball only sways
UNREACHABLE_SHARE = 0.15
UNREACHABLE_KINDS = ("lateral", "short", "over")
UNREACHABLE_LATERAL_RANGE = (0.7, 1.0)
FLOOR_RESTITUTION = 0.8
NOT_FEET_BODY_NAMES = r"^(?!.*_ankle_roll_link$).+$"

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

# ── K5: the curriculum. The runs before widened throws, perception and hold rules linearly between the env steps
#    50 000 and 250 000, whether or not the policy kept up (the sixth run fell from 69 to 40 % catches around iteration
#    10 400). Now the difficulty rises while at least 70 % of the launched throws in play succeed and falls below 50 %
#    (the thresholds of the stages D and E, set for the catch rate with action noise, pitfall 35), with the old
#    schedule as a floor up to half the difficulty. Easy and final values are those of the runs before, plus the
#    measurement noise: none at difficulty 0, 5 mm at 1, and with it the noise of the velocity, which is formed from
#    two positions (0.85 m/s at 1). Where a throw comes from and its launch noise are staged per throw; the hold rules
#    and the perception follow the difficulty itself, so that at the end every throw has the perception assumed for
#    the robot. A failure is a lost ball or leaving the reference after the launch ──
_STEP_CURRICULUM = CurriculumCfg().ball_throws.params
DIFFICULTY_EASY = {**_STEP_CURRICULUM["easy"], "obs_pos_noise_std": 0.0}
DIFFICULTY_FINAL = {**_STEP_CURRICULUM["final"], "obs_pos_noise_std": 0.005}
DIFFICULTY_PER_THROW = ("throw_distance_range", "throw_direction_range", "velocity_noise")
DIFFICULTY_FAILURES = ("ball_dropped", "anchor_pos", "anchor_ori", "ee_body_pos")
DIFFICULTY_GATE = {"up": 0.7, "down": 0.5, "step": 1e-4, "smoothing": 0.01}
DIFFICULTY_FLOOR_MAX = 0.5


@configclass
class Unified7CurriculumCfg:
    throw_difficulty = CurrTerm(
        func=mdp.throw_difficulty,
        params={
            "command_name": "ball_throw",
            "easy": DIFFICULTY_EASY,
            "final": DIFFICULTY_FINAL,
            "per_throw": DIFFICULTY_PER_THROW,
            "failure_terms": DIFFICULTY_FAILURES,
            "floor_start_step": _STEP_CURRICULUM["start_step"],
            "floor_end_step": _STEP_CURRICULUM["end_step"],
            "floor_max": DIFFICULTY_FLOOR_MAX,
            **DIFFICULTY_GATE,
        },
    )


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


def apply_success_curriculum(cfg):
    """K5: the curriculum by success (``Unified7CurriculumCfg``) instead of the one by training steps."""
    cfg.curriculum = Unified7CurriculumCfg()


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


def apply_ball_out_of_play(cfg, training: bool):
    """K3: the wind-up before a reported throw and no gap at its release; with ``training`` also the throws beyond
    reach (reference standing, not in play, their loss a truncation) and the floor a ball bounces on."""
    cmd = cfg.commands.ball_throw
    cmd.windup_paths = WINDUP_PATHS
    cmd.report_through_release = True
    if not training:
        return
    cmd.unreachable_share = UNREACHABLE_SHARE
    cmd.unreachable_kinds = UNREACHABLE_KINDS
    cmd.unreachable_lateral_range = UNREACHABLE_LATERAL_RANGE
    cmd.unreachable_not_in_play = True
    cmd.unreachable_reference_stands = True
    cfg.terminations.ball_let_go = DoneTerm(
        func=mdp.ball_let_go,
        time_out=True,
        params={"command_name": "ball_throw", "wait_s": POST_LOSS_S, "motion_command_name": "motion"},
    )
    # the floor: the ball rebounds, the feet do not (their shapes drawn without restitution, the other links as before)
    cfg.scene.terrain.physics_material.restitution = FLOOR_RESTITUTION
    cfg.sim.physics_material = cfg.scene.terrain.physics_material
    material = cfg.events.physics_material.params
    material["asset_cfg"] = SceneEntityCfg("robot", body_names=NOT_FEET_BODY_NAMES)
    cfg.events.physics_material_feet = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET_BODY_NAMES),
            "static_friction_range": material["static_friction_range"],
            "dynamic_friction_range": material["dynamic_friction_range"],
            "restitution_range": (0.0, 0.0),
            "num_buckets": material["num_buckets"],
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
        apply_success_curriculum(cfg)  # K5
        apply_mirrored_clips(cfg)  # K6
        apply_fixstand_starts(cfg)  # K8
        apply_lively_ball(cfg)  # K9
    apply_free_arms(cfg)  # K2
    apply_ball_out_of_play(cfg, training)  # K3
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
