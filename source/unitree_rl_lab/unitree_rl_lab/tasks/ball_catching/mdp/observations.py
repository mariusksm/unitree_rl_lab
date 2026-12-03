from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms, yaw_quat

from unitree_rl_lab.tasks.ball_catching.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def ball_pos_vel_b(
    env: ManagerBasedEnv,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Ball position (relative to robot root) and linear velocity, in the robot's yaw frame.

    This is the frame reproducible on hardware from VICON data (ball and robot-base
    tracking), independent of the robot's heading in the world.

    Returns (num_envs, 6): [pos_b (3), vel_b (3)].
    """
    ball: RigidObject = env.scene[ball_name]
    robot: Articulation = env.scene[asset_cfg.name]
    heading = yaw_quat(robot.data.root_quat_w)
    pos_b = quat_apply_inverse(heading, ball.data.root_pos_w - robot.data.root_pos_w)
    vel_b = quat_apply_inverse(heading, ball.data.root_lin_vel_w)
    return torch.cat([pos_b, vel_b], dim=1)


def ball_to_hands_b(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    ball_name: str = "ball",
) -> torch.Tensor:
    """Vector from the midpoint of the hand bodies to the ball, in the robot's yaw frame.

    Pass the hand bodies via ``asset_cfg`` (e.g. ``SceneEntityCfg("robot",
    body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"])``) so the body
    indices are resolved once by the observation manager.

    Returns (num_envs, 3).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ball: RigidObject = env.scene[ball_name]
    hands_mid = asset.data.body_pos_w[:, asset_cfg.body_ids].mean(dim=1)
    heading = yaw_quat(asset.data.root_quat_w)
    return quat_apply_inverse(heading, ball.data.root_pos_w - hands_mid)


def _ballistic_intercept(pos_b: torch.Tensor, vel_b: torch.Tensor, catch_height: float, max_time: float):
    """Descending crossing of a drag-free ball trajectory with the plane ``catch_height`` above the root.

    ``pos_b`` / ``vel_b``: ball position relative to the root and velocity, both in the yaw frame (gravity
    along -z). Returns (num_envs, 3): [intercept_x_b, intercept_y_b, time_to_go]; if the trajectory never
    reaches the plane, time-to-go is 0 and the current position is returned.
    """
    g = 9.81
    # descending root of  z0 + vz*t - g*t²/2 = z_plane
    vz = vel_b[:, 2]
    disc = vz * vz + 2.0 * g * (pos_b[:, 2] - catch_height)
    t_go = (vz + torch.sqrt(torch.clamp(disc, min=0.0))) / g
    t_go = torch.where(disc > 0.0, t_go.clamp(0.0, max_time), torch.zeros_like(t_go))
    intercept_xy = pos_b[:, :2] + vel_b[:, :2] * t_go.unsqueeze(1)
    return torch.cat([intercept_xy, t_go.unsqueeze(1)], dim=1)


def ball_intercept_b(
    env: ManagerBasedEnv,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    catch_height: float = 0.15,
    max_time: float = 3.0,
) -> torch.Tensor:
    """Predicted ballistic interception point and time-to-go from the TRUE ball state (critic).

    Solves for the (descending) crossing of the ball's ballistic trajectory with the
    horizontal catch plane ``catch_height`` above the robot root (default: belly height
    of the underhand two-arm catch) and returns the predicted crossing point relative to
    the root, rotated into the robot's yaw frame. If the trajectory never reaches the
    plane, time-to-go is 0 and the current ball position is returned instead.

    This is the timing signal catching lives on, and the same ballistic prediction
    the deployment pipeline computes from the filtered VICON stream. It ignores air
    drag on purpose (simple to reproduce on hardware): for the light 15 cm ball the
    early prediction lands up to ~0.3 m too far, the error shrinks as time-to-go drops.
    While the ball is parked before the throw, the output is the "if it fell now"
    point — a smooth, informative signal.

    Returns (num_envs, 3): [intercept_x_b, intercept_y_b, time_to_go].
    """
    state = ball_pos_vel_b(env, ball_name, asset_cfg)
    return _ballistic_intercept(state[:, :3], state[:, 3:], catch_height, max_time)


def ball_perceived_pos_vel_b(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """Ball position (relative to the root) and velocity in the yaw frame as the robot perceives it (actor).

    Comes from the VICON model of the ball command (detection delay, latency, noise, bursts of dropouts,
    occlusion in the catch box, ballistic coasting); zeros while the ball is not visible. Corruption lives
    in the command so that all ball terms of the actor see the same estimate; give these terms no extra
    observation noise.

    Returns (num_envs, 6): [pos_b (3), vel_b (3)].
    """
    command = env.command_manager.get_term(command_name)
    return torch.cat([command.perceived_pos_b, command.perceived_vel_b], dim=1)


def ball_visible(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """1 while the robot has a ball estimate (fresh measurement or coasting), else 0. Returns (num_envs, 1)."""
    command = env.command_manager.get_term(command_name)
    return command.ball_visible.float().unsqueeze(1)


def ball_shown_not_in_play(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """1 while the actor sees a ball that is not in play: before the launch (held by the thrower,
    ``show_parked_ball_prob``) or after the throw was lost (on the floor, ``hide_lost_ball_prob``), else 0.
    Returns (num_envs, 1). Not an actor or critic input: the observation group ``anchor_mask`` of Advanced-S, read by
    ``AnchoredPPO``'s masked anchor (the robot must act as if it saw no ball)."""
    command = env.command_manager.get_term(command_name)
    not_in_play = ~command.launched | command.throw_failed
    return (command.ball_visible & not_in_play).float().unsqueeze(1)


def ball_perceived_intercept_b(
    env: ManagerBasedEnv, command_name: str = "ball_throw", catch_height: float = 0.15, max_time: float = 3.0
) -> torch.Tensor:
    """:func:`ball_intercept_b` computed from the perceived ball state (actor); zeros while not visible.

    Returns (num_envs, 3): [intercept_x_b, intercept_y_b, time_to_go].
    """
    command = env.command_manager.get_term(command_name)
    intercept = _ballistic_intercept(command.perceived_pos_b, command.perceived_vel_b, catch_height, max_time)
    return intercept * command.ball_visible.float().unsqueeze(1)


# ── observation contract 2 (K1 of the Unified-7 plan; spec Section 6.1). The perception lives in the ball command
#    (``BallCommandCfg.flight_flag``), these terms only read it ──


def ball_perceived_intercept_drag_b(
    env: ManagerBasedEnv, command_name: str = "ball_throw", catch_height: float = 0.15, max_time: float = 3.0,
    drag_per_mass: float = 0.0355,
) -> torch.Tensor:
    """Actor, contract 2: where and when the perceived ball comes down through the plane ``catch_height`` above the
    root, with the ball's nominal air drag (``drag_per_mass`` = ½ ρ c_d A / m in 1/m), and only for a ball the pipeline
    flags as in free flight; zeros otherwise (``BallCommand.intercepts``). A ball in the thrower's hand or on the floor
    then predicts nothing, where the first contract's term reported a ball about to arrive.

    Returns (num_envs, 3): [intercept_x_b, intercept_y_b, time_to_go].
    """
    command = env.command_manager.get_term(command_name)
    return command.intercepts(catch_height, max_time, drag_per_mass)[0]


def ball_intercept_drag_b(
    env: ManagerBasedEnv, command_name: str = "ball_throw", catch_height: float = 0.15, max_time: float = 3.0,
    drag_per_mass: float = 0.0355,
) -> torch.Tensor:
    """Critic, contract 2: the same crossing from the TRUE ball state with this throw's drag and the ball's mass, zeros
    unless the ball is airborne. ``drag_per_mass`` is the actor term's value: both terms share one evaluation.

    Returns (num_envs, 3): [intercept_x_b, intercept_y_b, time_to_go].
    """
    command = env.command_manager.get_term(command_name)
    return command.intercepts(catch_height, max_time, drag_per_mass)[1]


def ball_in_flight(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """Actor, contract 2: 1 while the robot has a ball estimate that the pipeline flags as in free flight, else 0
    (``BallCommand.ball_in_flight``: late at the release, set again between the bounces of a lost ball, wrong in a
    share of the throws). Returns (num_envs, 1)."""
    command = env.command_manager.get_term(command_name)
    return command.ball_in_flight.float().unsqueeze(1)


def ball_measurement_age(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """Actor, contract 2: control steps since the last fresh measurement reached the robot, as a share of the steps
    the estimate is coasted (``max_coast_steps``): 0 with a fresh measurement, up to 1 while it is predicted from an
    older one; 0 while no ball is visible. The transport latency is not part of it (the robot does not know it).
    Returns (num_envs, 1)."""
    command = env.command_manager.get_term(command_name)
    limit = max(int(command.cfg.max_coast_steps), 1)
    age = command._steps_since_measurement.clamp(max=limit).float() / limit
    return (age * command.ball_visible.float()).unsqueeze(1)


def ball_flight_state(env: ManagerBasedEnv, command_name: str = "ball_throw") -> torch.Tensor:
    """Critic, contract 2: [the ball is airborne (true state), the flight flag as the actor gets it, a measurement of
    this throw's flying ball has reached the robot]. The last one stays set for the rest of the throw, also while the
    ball is hidden in the hands; from it on the arms are tied to the reference (Unified 7, ``apply_free_arms``).
    Returns (num_envs, 3)."""
    command = env.command_manager.get_term(command_name)
    seen = command.steps_since_seen_flying > 0
    return torch.stack([command.airborne.float(), command.ball_in_flight.float(), seen.float()], dim=-1)


def time_to_launch(env: ManagerBasedEnv, command_name: str = "ball_throw", scale_s: float = 8.0) -> torch.Tensor:
    """Critic, contract 2: time until the ball is launched as a share of ``scale_s``, clamped to [0, 1]; 0 once it is
    launched or without a throw. The wait is drawn per throw and no input shows it, so the critic could only average
    over it. Returns (num_envs, 1)."""
    command = env.command_manager.get_term(command_name)
    return (command.time_to_launch / scale_s).clamp(0.0, 1.0).unsqueeze(1)


def palm_forces(
    env: ManagerBasedEnv, command_name: str = "ball_throw", scale_n: float = 10.0, max_value: float = 3.0
) -> torch.Tensor:
    """Critic, contract 2: force between the ball and the [left, right] hand body in the last control step, divided
    by ``scale_n`` and clamped to ``max_value`` (the ball weighs 1.1 N; the sixth Unified run held it with about 6 N
    per palm). Returns (num_envs, 2)."""
    command = env.command_manager.get_term(command_name)
    # only once the throw is launched: right after a reset the sensor may still hold the contact of the episode before
    return (command.palm_forces / scale_n).clamp(max=max_value) * command.launched.unsqueeze(1).float()


def episode_kind(env: ManagerBasedEnv, value: float = 0.0) -> torch.Tensor:
    """Critic, contract 2: the kind of episode, 0 with a reference motion (Unified) and 1 under deployment conditions
    (the Advanced tasks). Constant per task so far; the mixed continuation of the Unified-7 plan sets it per
    environment, so the slot has to exist from the main run on. Returns (num_envs, 1)."""
    return torch.full((env.num_envs, 1), float(value), device=env.device)


PRIVILEGED_PARAMS_DIM = 12


def _material_means(asset: Articulation, bodies: list[str]) -> torch.Tensor:
    """Mean [static friction, dynamic friction, restitution] over the collision shapes of ``bodies``, per env (n, 3).
    The shapes of each link are counted as Isaac Lab's ``randomize_rigid_body_material`` counts them."""
    view = asset.root_physx_view
    materials = view.get_material_properties()  # (n, shapes, 3)
    counts = [asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
    starts = [sum(counts[:b]) for b in range(len(counts))]
    ids = asset.find_bodies(bodies, preserve_order=True)[0]
    shapes = [k for b in ids for k in range(starts[b], starts[b] + counts[b])]
    return materials[:, shapes].mean(dim=1)


def privileged_params(
    env: ManagerBasedEnv,
    command_name: str = "ball_throw",
    hand_body_names: tuple[str, ...] = ("left_wrist_yaw_link", "right_wrist_yaw_link"),
    foot_body_names: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link"),
) -> torch.Tensor:
    """Critic, contract 2: what was drawn for this robot and this throw and decides how a throw goes, none of it an
    actor input. Centred and scaled to about [-1, 1] over the trained ranges:

    0 ball restitution, 1 ball friction, 2 ball mass, 3 drag per mass of this throw, 4 restitution and 5 friction of
    the hands (means over the shapes of both rubber hands), 6 friction of the feet, 7 latency of this throw's
    measurements (steps), 8 action delay of this episode and 9 the robot's gain factor (K11, zero where a task does
    not randomize them), 10-11 reserved (zero): the mixed continuation resumes the critic, so its input cannot grow.

    The materials and masses are startup randomizations, read from PhysX. They are kept from the first control step on:
    the observation manager calls every term once while it is set up, before the startup events have run.
    Returns (num_envs, 12)."""
    command = env.command_manager.get_term(command_name)
    cache = getattr(env, "_privileged_static", None)
    if cache is None or env.common_step_counter == 0:
        ball_view = command.ball.root_physx_view
        ball = ball_view.get_material_properties()[:, 0].to(env.device).float()  # (n, 3)
        mass = ball_view.get_masses()[:, 0].to(env.device).float()
        hands = _material_means(command.robot, list(hand_body_names)).to(env.device).float()
        feet = _material_means(command.robot, list(foot_body_names)).to(env.device).float()
        static = torch.zeros(env.num_envs, PRIVILEGED_PARAMS_DIM, device=env.device)
        static[:, 0] = (ball[:, 2] - 0.6) / 0.4  # ball restitution 0.5-1.0 in Unified 7 (-0.25 to 1), 0.2-0.6 before
        static[:, 1] = (ball[:, 0] - 0.55) / 0.25  # ball friction 0.3-0.8
        static[:, 2] = (mass - 0.112) / 0.015
        static[:, 4] = (hands[:, 2] - 0.25) / 0.25  # the randomization draws 0-0.5 per shape
        static[:, 5] = (hands[:, 0] - 0.95) / 0.65  # 0.3-1.6 per shape
        static[:, 6] = (feet[:, 0] - 0.95) / 0.65
        cache = env._privileged_static = (static, mass)
    static, mass = cache
    out = static.clone()
    out[:, 3] = (command._drag_coeff / mass - 0.037) / 0.012  # 0.025-0.049 1/m over drag coefficient and mass
    out[:, 7] = command._obs_delay.float() / max(int(command._meas_valid.shape[1]) - 1, 1)
    # actuator dynamics (K11), zero where a task does not randomize them
    action_term = env.action_manager.get_term(env.action_manager.active_terms[0])
    longest = int(getattr(action_term.cfg, "delay_steps_range", (0, 0))[1])
    if longest > 0:
        out[:, 8] = action_term.delay_steps.float() / (0.5 * longest) - 1.0
    gain_scale = getattr(env, "_actuator_gain_scale", None)
    if gain_scale is not None:
        out[:, 9] = (gain_scale - 1.0) / 0.2
    return out


def hand_pos_b(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Positions of the bodies in ``asset_cfg`` relative to the robot root, in the robot's yaw frame.

    Returns (num_envs, N_bodies * 3): concatenated relative positions.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    rel = asset.data.body_pos_w[:, asset_cfg.body_ids] - asset.data.root_pos_w.unsqueeze(1)
    heading = yaw_quat(asset.data.root_quat_w).unsqueeze(1).expand(-1, rel.shape[1], -1)
    return quat_apply_inverse(heading, rel).reshape(env.num_envs, -1)


def catch_phase(env: ManagerBasedEnv, command_name: str = "ball_throw", loss_window_s: float = 3.0) -> torch.Tensor:
    """Phase of the throw for the critic (since 2026-11-01): [launched, confirmed, time since the confirmation as a
    share of the hold phase, lost, time since the loss as a share of ``loss_window_s``]. The reward depends on it
    (contact rules, approach terms only until the confirmation), and a critic with 5 frames of history cannot tell how
    long the ball has been held or lost; since chain v2 (2026-11-20) a lost ball ends Unified's episode
    ``loss_window_s`` later at the latest (``mdp.ball_lost_since``). The loss entries are zero without
    ``rethrow_after_loss`` or ``track_loss``.
    Returns (num_envs, 5)."""
    command = env.command_manager.get_term(command_name)
    hold_s = max(float(command.cfg.hold_after_catch_s), 1e-6)
    held = (command.steps_since_confirm.float() * env.step_dt / hold_s).clamp(0.0, 1.0)
    lost_for = (command.time_since_loss / max(loss_window_s, 1e-6)).clamp(0.0, 1.0)
    return torch.stack(
        [command.launched.float(), command.confirmed.float(), held, command.throw_failed.float(), lost_for], dim=-1
    )


def dummy_zeros(env: ManagerBasedEnv, dim: int) -> torch.Tensor:
    """Returns a zero tensor. Used to pad observation space for transfer learning."""
    return torch.zeros(env.num_envs, dim, device=env.device)
