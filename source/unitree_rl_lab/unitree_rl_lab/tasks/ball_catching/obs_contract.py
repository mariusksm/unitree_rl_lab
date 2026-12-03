"""Observation contract 2 of the ball tasks (K1 of the Unified-7 plan; spec Section 6.1).

The first contract (actor 103 values per frame, critic 313) stays the default of every task, so the actors trained on
it (Unified runs up to the sixth, Advanced-A to S, the pilot of the seventh run) can still be evaluated. Contract 2 is
switched on per task with :func:`apply_contract_2`; it has to be fixed before the seventh Unified run starts, because
an actor's input cannot change afterwards.

What changes for the actor (105 values per frame):

- ``ball_intercept`` is predicted with the ball's nominal air drag, and only for a ball the pipeline flags as in free
  flight. The first contract predicted the drag-free crossing for every reported ball: one held by the thrower looked
  like a ball arriving in 0.2 s a few metres away, one on the floor like a ball arriving here and now, and the actors
  ran toward both (pitfalls 39, 40).
- ``ball_in_flight`` (new): that flag.
- ``ball_meas_age`` (new): how old the measurement behind the estimate is.

The critic (332 values per frame) gets the same intercept from the true state and five slots appended: the kind of
episode, what was drawn for robot and throw, the time to the launch, the forces on the palms and the flight state.

With the contract comes the perception the Unified-7 plan assumes for the live pipeline (decision 4 of its Section 8,
oriented on Phillip's bridge and deploy term): the velocity is the difference of two VICON samples, a ball hidden in
the catch box stays hidden for the rest of the throw (if lost balls are hidden at all), the flight flag is wrong in
2 % of the throws, and while a measurement is missing a slow ball that is not flagged as flying keeps its last value
instead of being coasted with gravity.
"""

from __future__ import annotations

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import unitree_rl_lab.tasks.ball_catching.mdp as mdp

# ½ ρ c_d A / m of the nominal ball (∅15 cm, 112 g) with the middle drag coefficient, as the catchability gate assumes
NOMINAL_DRAG_PER_MASS = round(0.5 * 1.2 * 0.375 * math.pi * 0.075**2 / 0.112, 4)  # 0.0355 1/m
# the actor's and the critic's intercept term share one evaluation in the command: both must get these arguments
INTERCEPT = {"command_name": "ball_throw", "catch_height": 0.15, "max_time": 3.0, "drag_per_mass": NOMINAL_DRAG_PER_MASS}
VICON_DT = 1.0 / 120.0  # s between the two position samples the bridge forms the velocity from
FLIGHT_FLAG_ERROR_PROB = 0.02  # share of the throws whose flight flag is wrong throughout


@configclass
class ActorV2Cfg(ObsGroup):
    """Actor of contract 2, the same in every task that uses it (Unified 7 and the stages its actor is evaluated or
    fine-tuned in). The proprioception is that of the first contract."""

    # -- ball as the robot perceives it via VICON (BallCommand); no observation noise here, the command adds it --
    ball_state = ObsTerm(func=mdp.ball_perceived_pos_vel_b, params={"command_name": "ball_throw"})
    ball_visible = ObsTerm(func=mdp.ball_visible, params={"command_name": "ball_throw"})
    ball_intercept = ObsTerm(func=mdp.ball_perceived_intercept_drag_b, params=dict(INTERCEPT))
    ball_in_flight = ObsTerm(func=mdp.ball_in_flight, params={"command_name": "ball_throw"})
    ball_meas_age = ObsTerm(func=mdp.ball_measurement_age, params={"command_name": "ball_throw"})
    # -- proprioception --
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = 5
        self.enable_corruption = True
        self.concatenate_terms = True


def critic_v2(base: type, kind: float, name: str, module: str) -> type:
    """The critic group of contract 2 for one task: ``base`` (its critic of the first contract) with the intercept
    from the true state computed with drag, and five slots appended. ``kind`` is the task's kind of episode (0 with a
    reference motion, 1 under deployment conditions). One builder for all tasks, so their layouts cannot drift apart;
    the class gets ``name`` in ``module`` (the task's config module), where it has to be assigned."""

    @configclass
    class CriticV2Cfg(base):
        ball_intercept = ObsTerm(func=mdp.ball_intercept_drag_b, params=dict(INTERCEPT))
        episode_kind = ObsTerm(func=mdp.episode_kind, params={"value": kind})
        privileged_params = ObsTerm(func=mdp.privileged_params, params={"command_name": "ball_throw"})
        time_to_launch = ObsTerm(func=mdp.time_to_launch, params={"command_name": "ball_throw"})
        palm_forces = ObsTerm(func=mdp.palm_forces, params={"command_name": "ball_throw"})
        ball_flight = ObsTerm(func=mdp.ball_flight_state, params={"command_name": "ball_throw"})

    CriticV2Cfg.__name__ = CriticV2Cfg.__qualname__ = name
    CriticV2Cfg.__module__ = module
    return CriticV2Cfg


def apply_contract_2(cfg, critic: type):
    """Switch a ball task's config to observation contract 2: the shared actor group, the task's ``critic`` group
    (from :func:`critic_v2`) and the perception that goes with it. Call it last in the config's ``__post_init__``."""
    cfg.observations.policy = ActorV2Cfg()
    cfg.observations.critic = critic()
    cmd = cfg.commands.ball_throw
    cmd.flight_flag = True
    cmd.flight_flag_error_prob = FLIGHT_FLAG_ERROR_PROB
    cmd.obs_vel_fd_dt = VICON_DT
    cmd.hide_after_catch_zone = True
    cmd.coast_only_in_flight = True
