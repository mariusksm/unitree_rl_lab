from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, sample_uniform, yaw_quat

from unitree_rl_lab.tasks.ball_catching import rubber_hand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRAVITY = 9.81


def flight_time_from_apex(release_z, target_z, apex_z):
    """Flight time (s) of a drag-free lob from ``release_z`` over ``apex_z`` down to ``target_z`` (heights in m).

    Works on floats and tensors; the apex must not be below the release or the target height.
    """
    return ((2.0 * (apex_z - release_z) / GRAVITY) ** 0.5) + ((2.0 * (apex_z - target_z) / GRAVITY) ** 0.5)


def closest_catchable_approach(
    pos_b: torch.Tensor,
    vel_b: torch.Tensor,
    center: torch.Tensor,
    height_range: tuple[float, float],
    drag_per_mass: float,
    step: float = 0.01,
    horizon: float = 2.0,
) -> torch.Tensor:
    """How close (m, horizontal) a ball comes to ``center`` while it is at a catchable height, predicted from its
    measured position and velocity (n, 3; root yaw frame) under gravity and quadratic air drag (acceleration
    -drag_per_mass |v| v) for ``horizon`` s. Only the points of the path between ``height_range`` (m above the root)
    count; inf if the ball never is at such a height. Steps of ``step`` s (velocity with the drag at the step start,
    position with the mean velocity: exact for gravity alone). Used by the catchability gate of ``BallCommand``;
    ``sim2sim/ball.py`` has the numpy twin.
    """
    pos, vel = pos_b.clone(), vel_b.clone()
    gravity = torch.tensor([0.0, 0.0, -GRAVITY], device=pos.device)
    closest = torch.full_like(pos[:, 0], float("inf"))
    for _ in range(int(round(horizon / step))):
        new_vel = vel + (gravity - drag_per_mass * vel.norm(dim=-1, keepdim=True) * vel) * step
        pos = pos + 0.5 * (vel + new_vel) * step
        vel = new_vel
        catchable = (pos[:, 2] >= height_range[0]) & (pos[:, 2] <= height_range[1])
        distance = (pos[:, :2] - center).norm(dim=-1)
        closest = torch.where(catchable, torch.minimum(closest, distance), closest)
    return closest


def drag_intercept(
    pos_b: torch.Tensor,
    vel_b: torch.Tensor,
    drag_per_mass: torch.Tensor | float,
    catch_height: float,
    max_time: float,
    nodes: int = 24,
    passes: int = 3,
    iterations: int = 2,
    tolerance: float = 0.05,
) -> torch.Tensor:
    """Where and when a ball comes down through the plane ``catch_height`` above the root, under gravity and quadratic
    air drag (acceleration -drag_per_mass |v| v), from its position relative to the root and its velocity (n, 3; yaw
    frame, gravity along -z). Returns (n, 3): [x, y, time to go]; zeros where the ball does not come down through the
    plane (observation contract 2, spec Section 6.1; ``sim2sim/ball.py`` has the numpy twin).

    The crossing time starts at the drag-free one and takes ``iterations`` Newton steps on the height with drag. The
    drag enters as in :meth:`BallCommand._drag_displacement`: its displacement D(t) = ∫0^t (t - s) a(s) ds by the
    trapezoid rule on ``nodes`` intervals, the velocity along the path refined by ``passes`` Picard passes. Against a
    fine Runge-Kutta integration the crossing point is off by less than 3 mm for the throws of the tasks (the drag-free
    crossing by 3 cm in the median and up to 0.66 m), and by less than 1 cm for lobs up to 7 m high.

    No crossing: the ball is below the plane and falling, the drag-free path never reaches the plane, or the height
    after the last Newton step is more than ``tolerance`` off it (a path that drag keeps just below the plane). The time is clamped to ``max_time``; a ball
    still above the plane then is reported where it is at ``max_time``.
    """
    z0, vz0 = pos_b[:, 2], vel_b[:, 2]
    disc = vz0 * vz0 + 2.0 * GRAVITY * (z0 - catch_height)
    t = ((vz0 + torch.sqrt(torch.clamp(disc, min=0.0))) / GRAVITY).clamp(0.0, max_time)
    if not isinstance(drag_per_mass, torch.Tensor):
        drag_per_mass = torch.full_like(z0, float(drag_per_mass))
    c = drag_per_mass.view(-1, 1, 1)
    gravity = torch.tensor([0.0, 0.0, -GRAVITY], device=pos_b.device)
    fractions = torch.linspace(0.0, 1.0, nodes + 1, device=pos_b.device)

    def flight(time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Displacement caused by the drag after ``time`` and the velocity then."""
        times = time.unsqueeze(1) * fractions  # (n, K+1)
        half_dt = (0.5 * time / nodes).view(-1, 1, 1)
        vel_free = vel_b.unsqueeze(1) + gravity * times.unsqueeze(-1)  # (n, K+1, 3)
        vel = vel_free
        for _ in range(passes):
            acc = -c * torch.norm(vel, dim=-1, keepdim=True) * vel
            dv = torch.cumsum((acc[:, 1:] + acc[:, :-1]) * half_dt, dim=1)
            vel = vel_free + torch.cat([torch.zeros_like(dv[:, :1]), dv], dim=1)
        acc = -c * torch.norm(vel, dim=-1, keepdim=True) * vel
        integrand = (time.unsqueeze(1) - times).unsqueeze(-1) * acc
        return ((integrand[:, 1:] + integrand[:, :-1]) * half_dt).sum(dim=1), vel[:, -1]

    for _ in range(iterations):
        drag, vel_end = flight(t)
        height = z0 + vz0 * t - 0.5 * GRAVITY * t * t + drag[:, 2]
        # Newton on the descending branch; near the apex the vertical speed is no usable slope
        t = (t + (height - catch_height) / torch.clamp(-vel_end[:, 2], min=0.5)).clamp(0.0, max_time)
    drag, _ = flight(t)
    height = z0 + vz0 * t - 0.5 * GRAVITY * t * t + drag[:, 2]
    ahead = (z0 >= catch_height) | (vz0 > 0.0)  # a ball below the plane that falls has passed it
    crossing = (disc > 0.0) & ahead & (((height - catch_height).abs() <= tolerance) | (t >= max_time - 1e-6))
    point = pos_b[:, :2] + vel_b[:, :2] * t.unsqueeze(1) + drag[:, :2]
    return torch.cat([point, t.unsqueeze(1)], dim=1) * crossing.unsqueeze(1).float()


class BallCommand(CommandTerm):
    """Single-throw ball command: an underhand lob into a two-arm catch in front of the belly.

    The throw follows the interim report (LocoMuJoCo ch. 7.6.2, mjlab ch. 9.4) and the VICON ball recordings
    of the mocap sessions. On reset (per env) it is sampled in the robot's heading (yaw) frame and frozen,
    so moving toward the thrower gains nothing:

    - release point: ``throw_distance_range`` m from the root at azimuth ``throw_direction_range``
      around the heading, ``release_height_range`` m above the ground;
    - target point: ``target_forward_range`` / ``target_lateral_range`` in front of the root,
      ``target_height_range`` m above the ground;
    - apex height from ``apex_height_range``, which fixes the flight time.

    With ``aim_at_launch`` (Advanced-S) the aim point moves with the robot until the launch: same offsets in the heading
    frame at the launch, as a thrower aims where the robot is when they throw; the release point stays.

    The ball is parked at the release point until the launch timer expires (``throw_delay_range``, optionally
    log-uniform so that long waits occur without making every episode long), so the policy has to stand and wait as
    in front of a real thrower. Then it is launched with the velocity that reaches the target after the flight time
    under gravity *and* quadratic air drag; the drag force is applied every control step during the flight.
    PhysX handles everything else (gravity, collisions).

    By default the command does NOT re-throw within an episode. With ``rethrow_after_catch`` (Advanced-C on, the real
    lifecycle) a completed catch takes the ball out of the hands and arms the next throw (``completed_now``), so an
    episode holds several throws. With ``rethrow_after_loss`` (Advanced-S) a lost ball ends only its throw
    (``throw_failed``, ``failed_now``): it stays where it lies for ``loss_settle_range`` seconds, then the next throw is
    armed; the episode then ends only by a fall or the time-out, so a fall costs every throw still to come and a lost
    ball only its own. Otherwise episode outcomes are owned by the termination terms (ball dropped / missed / caught /
    time out), which read the catch state tracked here:

    - ``secured_steps``: consecutive control steps for which the launched ball is inside the catch box in
      front of the torso (with ``hold_radius``: within that distance of the hold point), slow relative to the root,
      above ``secure_min_height``, in contact with the arms (both arms if ``require_both_arms``; with ``palm_hold``
      both palms, holding it from below) and, with ``max_torso_force``, not squeezed against the torso; with
      ``contact_map`` the contact rules of the phase replace the torso limit (see the cfg). Reaching
      ``cfg.secure_steps`` confirms the catch (``confirmed``, ``confirmed_now`` on that one step).
    - ``hold_quality`` (``contact_map``): a graded version of the same for the reward, see the attribute.
    - ``catch_complete``: the confirmed catch has lasted ``hold_after_catch_s`` (hold phase: the robot keeps the
      ball and stands still, as after a real catch). With 0 the confirmation itself completes the catch.

    It also models how the robot *perceives* the ball through the VICON pipeline (actor observations only;
    rewards, catch check and critic use the true state). Every control step the tracker produces a
    measurement of the ball relative to the root in the yaw frame. The measurement is valid once the ball is
    in flight for ``detection_delay_range``, unless it drops out (``obs_dropout_prob`` per step, or the whole
    stay in the catch box with probability ``hide_in_catch_zone_prob`` per throw: the arms occlude it).
    The measurement reaches the robot ``obs_delay_steps_range`` steps late with noise and a per-throw bias.
    Missing measurements are bridged by ballistic prediction for ``max_coast_steps``; after that the ball
    counts as lost. Result: ``perceived_pos_b`` / ``perceived_vel_b`` (zero while not visible) and
    ``ball_visible``. Two optional rules of the live pipeline: a lost ball is no longer reported
    (``hide_lost_ball_below`` / ``_beyond``, in the share ``hide_lost_ball_prob`` of the throws), and a throw predicted
    from its first measurement to pass beyond reach is never reported (``gate_max_deviation``, decided once per throw).
    With ``show_parked_ball_prob`` the ball is also reported before the launch, held by the thrower, in a share of the
    throws: VICON sees it there, too.

    Observation contract 2 (``flight_flag``; spec Section 6.1): the pipeline also judges whether the ball is in free
    flight right now (``ball_in_flight``, travelling with the measurement: late by the detection delay at the release,
    true again between the bounces of a ball on the floor, wrong in a share of the throws), and the interception point
    is predicted with air drag and only for a ball flagged as flying (:meth:`intercepts`). Further switches of the
    perception: the velocity formed as the difference of two position measurements (``obs_vel_fd_dt``, as Phillip's
    bridge forms it) and a ball that stays hidden for the rest of the throw once it was in the catch box
    (``hide_after_catch_zone``, as his deploy term hides it).
    """

    cfg: BallCommandCfg

    _NO_CONTACT = 1_000_000
    """Value of the steps-since-contact counter before the first contact of a throw."""

    def __init__(self, cfg: BallCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.ball: RigidObject = env.scene[cfg.asset_name]
        self.robot: Articulation = env.scene["robot"]

        # resolve hand body indices once
        self.hand_body_ids, _ = self.robot.find_bodies(cfg.hand_body_names, preserve_order=True)

        # ball contact sensor: the ball is the single sensor body, filtered against the arm links
        # (Isaac Lab only reports filtered contacts one-to-many). Columns are split into left/right arm.
        self.contact_sensor: ContactSensor | None = None
        self._torso_column: int | None = None
        self._hand_columns: torch.Tensor | None = None
        self._support_columns: torch.Tensor | None = None
        self._forbidden_columns: torch.Tensor | None = None
        if cfg.contact_sensor_name is not None:
            self.contact_sensor = env.scene.sensors[cfg.contact_sensor_name]
            filter_names = [path.rsplit("/", 1)[-1] for path in self.contact_sensor.cfg.filter_prim_paths_expr]
            forbidden = list(cfg.forbidden_body_names)
            missing = [name for name in forbidden if name not in filter_names]
            if missing:
                raise ValueError(f"Contact sensor '{cfg.contact_sensor_name}' has no forbidden filter body {missing}")
            self._contact_columns = []
            for side in ("left_", "right_"):
                # arm links of this side; forbidden bodies (upper arms) never count as an arm contact
                columns = [i for i, name in enumerate(filter_names) if name.startswith(side) and name not in forbidden]
                if not columns:
                    raise ValueError(
                        f"Contact sensor '{cfg.contact_sensor_name}' has no '{side}*' filter body: {filter_names}"
                    )
                self._contact_columns.append(torch.tensor(columns, dtype=torch.long, device=self.device))
            if cfg.torso_body_name is not None:
                if cfg.torso_body_name not in filter_names:
                    raise ValueError(
                        f"Contact sensor '{cfg.contact_sensor_name}' has no '{cfg.torso_body_name}' filter body: "
                        f"{filter_names}"
                    )
                self._torso_column = filter_names.index(cfg.torso_body_name)
            if cfg.palm_hold:
                missing = [name for name in cfg.hand_body_names if name not in filter_names]
                if missing:
                    raise ValueError(f"Contact sensor '{cfg.contact_sensor_name}' has no hand filter body {missing}")
                self._hand_columns = torch.tensor(
                    [filter_names.index(name) for name in cfg.hand_body_names], dtype=torch.long, device=self.device
                )
            if cfg.contact_map:
                if not cfg.palm_hold or self._torso_column is None:
                    raise ValueError("BallCommandCfg.contact_map needs palm_hold and torso_body_name")
                others = set(cfg.hand_body_names) | set(forbidden)
                support = [
                    i for i, name in enumerate(filter_names) if name.startswith(("left_", "right_")) and name not in others
                ]
                self._support_columns = torch.tensor(support, dtype=torch.long, device=self.device)
                self._forbidden_columns = torch.tensor(
                    [filter_names.index(name) for name in forbidden], dtype=torch.long, device=self.device
                )
        elif cfg.contact_map:
            raise ValueError("BallCommandCfg.contact_map needs a contact sensor")
        self._fixed_hold_point = (
            torch.tensor(cfg.hold_point, dtype=torch.float, device=self.device) if cfg.hold_point is not None else None
        )
        # palm centre and normal of the [left, right] hand in its body frame (palm hold)
        self._palm_points = torch.tensor(cfg.palm_points, dtype=torch.float, device=self.device)
        self._palm_normals = torch.tensor(cfg.palm_normals, dtype=torch.float, device=self.device)

        # per-environment state
        self.time_until_throw = torch.zeros(self.num_envs, device=self.device)
        self.time_since_throw = torch.zeros(self.num_envs, device=self.device)
        self.secured_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.confirmed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """The catch of the current throw is confirmed (``secured_steps`` reached ``secure_steps`` once)."""
        self.confirmed_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """The catch was confirmed in the last update (true on exactly one step per throw)."""
        self.steps_since_confirm = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        """Control steps since the confirmation (0 on the confirming step and before)."""
        self.completed_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``rethrow_after_catch``: a throw was completed in the last update and the next one armed (the catch state
        already belongs to the new throw)."""
        self.throw_failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``rethrow_after_loss``: the ball of the current throw is lost (below ``loss_height`` or farther than
        ``loss_distance``); the robot waits ``loss_settle_range`` before the next throw is armed."""
        self.failed_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``rethrow_after_loss``: the ball was lost in the last update (true on one step per lost throw)."""
        self._prev_ball_vel_z = torch.zeros(self.num_envs, device=self.device)  # floor_ends_throw: for the bounce test
        # flight_flag: the contact that is on at the end of the control step (s), and whether it covered all of it
        self._contact_run_s = torch.zeros(self.num_envs, device=self.device)
        self._contact_whole = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if cfg.coast_only_in_flight and not cfg.flight_flag:
            raise ValueError("BallCommandCfg.coast_only_in_flight needs flight_flag (without it nothing is ever flagged)")
        self._settle_left = torch.zeros(self.num_envs, device=self.device)
        self.time_since_loss = torch.zeros(self.num_envs, device=self.device)
        """Seconds since the throw was lost (``rethrow_after_loss`` or ``track_loss``); 0 while it is not."""
        self.arm_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        """Ball touches the [left, right] arm in the current control step (with ``palm_hold``: that hand's palm)."""
        self.torso_force = torch.zeros(self.num_envs, device=self.device)
        """Force (N) between the ball and ``cfg.torso_body_name`` in the current control step (0 without it)."""
        self.hold_distance = torch.zeros(self.num_envs, device=self.device)
        """Distance (m) of the ball from the hold point (0 without a hold point)."""
        self.hold_quality = torch.zeros(self.num_envs, device=self.device)
        """``contact_map``: how well the launched ball is held in [0, 1], q_palm · q_zone · q_contact: the share of
        palms carrying it times its height above them (``palm_support_height``), the kernel of ``hold_distance``
        (``hold_sigma``; without a hold radius 1 inside the catch box) and 1 if the contact rules of the phase hold."""
        self.support_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``contact_map``: the ball touches a support part (forearm, wrist, back of a hand, torso up to the limit)."""
        self.forbidden_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``contact_map``: the launched ball touches a forbidden body part or presses on the torso above the limit."""
        self._contact_magnitude: torch.Tensor | None = None
        self._steps_since_contact = torch.full(
            (self.num_envs, 2), self._NO_CONTACT, dtype=torch.long, device=self.device
        )
        self._spawn_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._flight_time = torch.ones(self.num_envs, device=self.device)
        self._apex_flight_time = torch.ones(self.num_envs, device=self.device)
        """Flight time from the apex alone, before ``max_horizontal_speed`` (``aim_at_launch`` recomputes the cap)."""
        self._aim_b = torch.zeros(self.num_envs, 2, device=self.device)
        """Sampled aim point in the heading frame (forward, left of the root), for ``aim_at_launch``."""
        self._level = torch.zeros(self.num_envs, device=self.device)
        """Level in [0, ``difficulty``] that the current throw drew for its staged ranges."""
        self._drag_coeff = torch.zeros(self.num_envs, device=self.device)
        """k = 0.5 * air density * drag coefficient * cross-section [kg/m]; drag force = -k |v| v."""
        self._ball_mass: torch.Tensor | None = None  # read at the first launch (after the startup mass DR)
        self._ball_radius = float(self.ball.cfg.spawn.radius)
        self._ball_area = math.pi * self._ball_radius**2
        self._in_zone = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # perception (VICON model): ring buffer of the true measurements, read with a per-throw delay
        buffer_len = cfg.obs_delay_steps_range[1] + 1
        self._meas_pos_b = torch.zeros(self.num_envs, buffer_len, 3, device=self.device)
        self._meas_vel_b = torch.zeros(self.num_envs, buffer_len, 3, device=self.device)
        self._meas_valid = torch.zeros(self.num_envs, buffer_len, dtype=torch.bool, device=self.device)
        self._meas_flying = torch.zeros(self.num_envs, buffer_len, dtype=torch.bool, device=self.device)
        """The measurement is of the ball in flight (not of the parked ball): only these count for the gate."""
        self._meas_index = 0
        self._obs_delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._detection_delay = torch.zeros(self.num_envs, device=self.device)
        self._obs_bias = torch.zeros(self.num_envs, 3, device=self.device)
        self._hide_in_zone = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hide_lost = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        """This throw's lost ball is hidden (``hide_lost_ball_prob``); otherwise it stays visible on the floor."""
        self._show_parked = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """This throw's ball is reported while it waits at the release point (``show_parked_ball_prob``)."""
        self._sway_amp = torch.zeros(self.num_envs, 3, device=self.device)
        self._sway_omega = torch.zeros(self.num_envs, 1, device=self.device)
        self._sway_phase = torch.zeros(self.num_envs, 3, device=self.device)
        self._sway_clock = torch.zeros(self.num_envs, 1, device=self.device)
        # the thrower's wind-up before a reported throw (cfg.windup_paths): recorded paths and what each throw draws
        self._windup: torch.Tensor | None = None
        if cfg.windup_paths:
            self._windup = torch.tensor([p["path"] for p in cfg.windup_paths], dtype=torch.float, device=self.device)
            self._windup_speed = torch.tensor(
                [p["release_speed"] for p in cfg.windup_paths], dtype=torch.float, device=self.device
            )
        self._windup_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._windup_scale = torch.ones(self.num_envs, device=self.device)
        self._windup_dir = torch.zeros(self.num_envs, 2, device=self.device)
        self._windup_dir[:, 0] = 1.0
        # throws beyond reach (cfg.unreachable_share)
        self.unreachable = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """This throw is aimed beyond the arms' reach (``unreachable_share``)."""
        self.not_in_play = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """This throw does not count as a throw to catch (``unreachable_not_in_play``): it cannot be confirmed or held,
        pays no approach reward, and losing it is no failure."""
        self._unreachable_aim = torch.full((self.num_envs, 3), float("nan"), device=self.device)
        """What an unreachable throw fixes of its aim point, seen from the robot: forward and left of the root (m, in
        its heading frame) and the height above the ground; NaN where the throw keeps its own value."""
        self.ball_lost = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """The launched ball is lost for this throw (``hide_lost_ball_below`` / ``_beyond``); the tracker no longer
        reports it."""
        self.ball_gated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``gate_max_deviation``: this throw was judged uncatchable at its first measurement and is never reported."""
        self._gate_decided = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._gate_center = torch.tensor(cfg.gate_center, dtype=torch.float, device=self.device)
        self._steps_since_measurement = torch.full(
            (self.num_envs,), self._NO_CONTACT, dtype=torch.long, device=self.device
        )
        self._dropout_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._last_pos_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._last_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.perceived_pos_b = torch.zeros(self.num_envs, 3, device=self.device)
        """Ball position relative to the root in the yaw frame as the robot perceives it (zero if not visible)."""
        self.perceived_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        """Ball velocity in the yaw frame as the robot perceives it (zero if not visible)."""
        self.ball_visible = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """The robot has a ball estimate (fresh measurement or ballistic coasting)."""
        self.steps_since_seen_flying = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        """Control steps since the first measurement of this throw's flying ball reached the robot (1 on that step, 0
        before): from then on the robot can know that a throw is under way. The parked ball of
        ``show_parked_ball_prob`` does not count."""
        self.steps_since_palm_contact = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        """Control steps since the launched ball first touched a palm in this throw (1 on that step, 0 before)."""
        # observation contract 2 (``flight_flag``): is the ball in free flight, and does the pipeline say so
        self.airborne = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``flight_flag``: the launched ball touches nothing in this control step (true state; critic)."""
        self.ball_in_flight = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``flight_flag``: the robot has a ball estimate and the pipeline flags it as in free flight (actor)."""
        self._airborne_time = torch.zeros(self.num_envs, device=self.device)
        self._contact_time = torch.zeros(self.num_envs, device=self.device)
        self._ballistic = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """The pipeline's judgement at the time of the measurement, before the latency and the per-throw error."""
        self._flight_end_delay = torch.zeros(self.num_envs, device=self.device)
        self._flag_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        """Per throw: 0 the flag as modelled, 1 wrong (every reported ball counts as flying), 2 wrong (never)."""
        self._meas_ballistic = torch.zeros(self.num_envs, buffer_len, dtype=torch.bool, device=self.device)
        self._flag_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._zone_latch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """``hide_after_catch_zone``: the launched ball was inside the catch box during this throw."""
        self._intercept_cache: tuple | None = None

        # identity quaternion (w,x,y,z) — ball orientation doesn't matter
        self._default_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        # gravity vector for the ballistic velocity computation
        self._gravity = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        self._catch_zone_lo = torch.tensor(
            [cfg.catch_zone_x[0], cfg.catch_zone_y[0], cfg.catch_zone_z[0]], device=self.device
        )
        self._catch_zone_hi = torch.tensor(
            [cfg.catch_zone_x[1], cfg.catch_zone_y[1], cfg.catch_zone_z[1]], device=self.device
        )

        self.metrics["ball_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ball_secured_time"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_time_after_confirm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hand_ball_distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ball_in_catch_zone"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ball_arm_contact"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ball_torso_force"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold_quality"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ball_forbidden_contact"] = torch.zeros(self.num_envs, device=self.device)
        if cfg.rethrow_after_catch:
            # completed throws of the episode (logged at the episode end, then zeroed by CommandTerm.reset)
            self.metrics["throws_completed"] = torch.zeros(self.num_envs, device=self.device)
        if cfg.rethrow_after_loss or cfg.track_loss:
            self.metrics["throws_lost"] = torch.zeros(self.num_envs, device=self.device)
        if cfg.gate_max_deviation is not None:
            self.metrics["throws_gated"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Ball position (3) + linear velocity (3) in world frame, shape (num_envs, 6).

        Note: not used as a policy observation (world coordinates include per-env
        origins). Policy observations use the yaw-frame terms in ``observations.py``.
        """
        return torch.cat([self.ball.data.root_pos_w, self.ball.data.root_lin_vel_w], dim=1)

    @property
    def launched(self) -> torch.Tensor:
        """Whether the ball of the current throw is in the air (or caught/dropped), shape (num_envs,)."""
        return self.time_until_throw <= 0.0

    @property
    def catch_complete(self) -> torch.Tensor:
        """The confirmed catch has lasted ``hold_after_catch_s``: the throw succeeded, shape (num_envs,)."""
        held = self.steps_since_confirm.float() * self._env.step_dt >= self.cfg.hold_after_catch_s - 1e-6
        if self.cfg.floor_ends_throw:
            # a ball that was confirmed and then lost in the hold phase did not succeed: where a loss ends the episode
            # only later (track_loss), the hold time would otherwise run out first and count the throw as caught
            return self.confirmed & held & ~self.throw_failed
        return self.confirmed & held

    @property
    def time_to_launch(self) -> torch.Tensor:
        """Seconds until the ball of the current throw is launched (0 once it is), shape (num_envs,)."""
        return self.time_until_throw.clamp(min=0.0)

    @property
    def palm_forces(self) -> torch.Tensor:
        """Force (N) between the ball and the [left, right] hand body in the last control step (the strongest over its
        physics steps), shape (num_envs, 2); zeros without ``palm_hold``."""
        if self._contact_magnitude is None or self._hand_columns is None:
            return torch.zeros(self.num_envs, 2, device=self.device)
        return self._contact_magnitude[:, self._hand_columns]

    def intercepts(self, catch_height: float, max_time: float, drag_per_mass: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Observation contract 2: where and when the ball comes down through the plane ``catch_height`` above the
        root (:func:`drag_intercept`), each (num_envs, 3) as [x, y, time to go] in the root's yaw frame:

        - as the actor gets it: from the perceived state with the nominal ``drag_per_mass`` (the pipeline knows the
          ball, not each throw's randomized drag and mass), zeros unless the estimate is flagged as in free flight
          (``ball_in_flight``);
        - from the true state with this throw's drag and the ball's mass (critic), zeros unless the ball is airborne.

        Both come from one batched evaluation, kept until the perception changes (the actor and the critic term ask
        with the same arguments)."""
        if not self.cfg.flight_flag:
            raise ValueError("BallCommand.intercepts (observation contract 2) needs BallCommandCfg.flight_flag")
        key = (catch_height, max_time, drag_per_mass)
        if self._intercept_cache is None or self._intercept_cache[0] != key:
            n = self.num_envs
            heading = yaw_quat(self.robot.data.root_quat_w)
            pos_b = quat_apply_inverse(heading, self.ball.data.root_pos_w - self.robot.data.root_pos_w)
            vel_b = quat_apply_inverse(heading, self.ball.data.root_lin_vel_w)
            # before the first launch the masses are not read yet (startup randomization, pitfall 12): nothing is
            # airborne then either, so the value does not matter
            mass = self._ball_mass if self._ball_mass is not None else float(self.ball.cfg.spawn.mass_props.mass)
            drag = torch.cat([torch.full((n,), float(drag_per_mass), device=self.device), self._drag_coeff / mass])
            both = drag_intercept(
                torch.cat([self.perceived_pos_b, pos_b]), torch.cat([self.perceived_vel_b, vel_b]), drag,
                catch_height, max_time,
            )
            self._intercept_cache = (
                key,
                both[:n] * self.ball_in_flight.unsqueeze(1).float(),
                both[n:] * self.airborne.unsqueeze(1).float(),
            )
        return self._intercept_cache[1], self._intercept_cache[2]

    def _update_metrics(self):
        self.metrics["ball_height"] = self.ball.data.root_pos_w[:, 2].clone()
        self.metrics["ball_secured_time"] = self.secured_steps.float() * self._env.step_dt
        self.metrics["hold_time_after_confirm"] = self.steps_since_confirm.float() * self._env.step_dt

    def _sample_throw(self, env_ids: Sequence[int]):
        """Sample release point, target point, flight time and drag of a new throw (heading frame)."""
        n = len(env_ids)
        device = self.device
        cfg = self.cfg

        root_pos = self.robot.data.root_pos_w[env_ids]
        heading = yaw_quat(self.robot.data.root_quat_w[env_ids])
        ground_z = self._env.scene.env_origins[env_ids, 2]

        # success-gated curriculum (Advanced-E): each throw draws a level in [0, difficulty] and interpolates the bounds
        # of the staged ranges from their easy (``*_range``) to their hard values (``*_range_hard``)
        level = torch.rand(n, device=device) * cfg.difficulty
        if cfg.level_frontier_share > 0.0:
            at_frontier = torch.rand(n, device=device) < cfg.level_frontier_share
            level = torch.where(at_frontier, torch.full_like(level, cfg.difficulty), level)
        self._level[env_ids] = level

        def staged(easy: tuple[float, float], hard: tuple[float, float] | None) -> torch.Tensor:
            if hard is None:
                return sample_uniform(*easy, (n,), device)
            low = easy[0] + level * (hard[0] - easy[0])
            high = easy[1] + level * (hard[1] - easy[1])
            return low + torch.rand(n, device=device) * (high - low)

        # staged_easy (Unified 7): the same level also widens where the throw comes from, from the easy range given
        # there to the field's own
        easy = cfg.staged_easy or {}
        if "throw_distance_range" in easy:
            distance = staged(easy["throw_distance_range"], cfg.throw_distance_range)
        else:
            distance = sample_uniform(*cfg.throw_distance_range, (n,), device)
        if "throw_direction_range" in easy:
            azimuth = staged(easy["throw_direction_range"], cfg.throw_direction_range)
        else:
            azimuth = sample_uniform(*cfg.throw_direction_range, (n,), device)
        if cfg.frontal_share > 0.0:
            # a share of throws from the front, as the recorded ones (2.8-3.3 m straight ahead)
            frontal = torch.rand(n, device=device) < cfg.frontal_share
            distance = torch.where(frontal, sample_uniform(*cfg.frontal_distance_range, (n,), device), distance)
            azimuth = torch.where(frontal, sample_uniform(*cfg.frontal_direction_range, (n,), device), azimuth)
        release = torch.stack([distance * torch.cos(azimuth), distance * torch.sin(azimuth), torch.zeros_like(distance)], dim=1)
        spawn = root_pos + quat_apply(heading, release)
        spawn[:, 2] = ground_z + sample_uniform(*cfg.release_height_range, (n,), device)
        self._spawn_pos[env_ids] = spawn

        aim = torch.zeros(n, 3, device=device)
        aim[:, 0] = staged(cfg.target_forward_range, cfg.target_forward_range_hard)
        aim[:, 1] = staged(cfg.target_lateral_range, cfg.target_lateral_range_hard)
        # what an unreachable throw fixes of its aim point (forward, left, height above the ground); NaN: as drawn
        fixed = torch.full((n, 3), float("nan"), device=device)
        self.unreachable[env_ids] = False
        if cfg.unreachable_share > 0.0:
            # a share aimed beyond the arms' reach: the robot has to let it go and stay upright
            far = torch.rand(n, device=device) < cfg.unreachable_share
            side = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
            lateral = side * sample_uniform(*cfg.unreachable_lateral_range, (n,), device)
            kinds = tuple(cfg.unreachable_kinds)
            if kinds == ("lateral",):  # to either side (Advanced-S); nothing else is drawn
                aim[:, 1] = torch.where(far, lateral, aim[:, 1])
                fixed[:, 1] = torch.where(far, lateral, fixed[:, 1])
            else:
                kind = torch.randint(0, len(kinds), (n,), device=device)
                short = sample_uniform(*cfg.unreachable_short_range, (n,), device)
                over_height = sample_uniform(*cfg.unreachable_over_height_range, (n,), device)
                over_back = sample_uniform(*cfg.unreachable_over_back_range, (n,), device)
                for k, name in enumerate(kinds):
                    hit = far & (kind == k)
                    if name == "lateral":
                        fixed[hit, 1] = lateral[hit]
                    elif name == "short":  # meets the floor in front of the robot
                        fixed[hit, 0] = short[hit]
                        fixed[hit, 2] = self._ball_radius
                    elif name == "over":  # passes over its head and comes down behind it
                        fixed[hit, 0] = -over_back[hit]
                        fixed[hit, 2] = over_height[hit]
                    else:
                        raise ValueError(f"BallCommandCfg.unreachable_kinds: unknown kind '{name}'")
                aim[:, :2] = torch.where(torch.isnan(fixed[:, :2]), aim[:, :2], fixed[:, :2])
            self.unreachable[env_ids] = far
        self._unreachable_aim[env_ids] = fixed
        self.not_in_play[env_ids] = self.unreachable[env_ids] & bool(cfg.unreachable_not_in_play)
        self._aim_b[env_ids] = aim[:, :2]
        target = root_pos + quat_apply(heading, aim)
        height = staged(cfg.target_height_range, cfg.target_height_range_hard)
        target[:, 2] = ground_z + torch.where(torch.isnan(fixed[:, 2]), height, fixed[:, 2])
        self._target_pos[env_ids] = target

        # the lob's apex fixes the flight time; farther throws are then faster, as with a human thrower
        apex = ground_z + staged(cfg.apex_height_range, cfg.apex_height_range_hard)
        apex = torch.maximum(apex, torch.maximum(spawn[:, 2], target[:, 2]) + 0.05)
        flight_time = flight_time_from_apex(spawn[:, 2], target[:, 2], apex)
        self._apex_flight_time[env_ids] = flight_time
        self._flight_time[env_ids] = self._cap_flight_time(spawn, target, flight_time)
        drag_coefficient = sample_uniform(*cfg.drag_coefficient_range, (n,), device)
        self._drag_coeff[env_ids] = 0.5 * cfg.air_density * drag_coefficient * self._ball_area

    def _cap_flight_time(self, spawn: torch.Tensor, target: torch.Tensor, flight_time: torch.Tensor) -> torch.Tensor:
        """``max_horizontal_speed``: a flat lob over a long distance would be faster than an underhand throw, so its
        flight is lengthened (a higher arc)."""
        if self.cfg.max_horizontal_speed is None:
            return flight_time
        horizontal = torch.norm(target[:, :2] - spawn[:, :2], dim=1)
        return torch.maximum(flight_time, horizontal / self.cfg.max_horizontal_speed)

    def _aim_at_robot(self, env_ids: torch.Tensor):
        """``aim_at_launch``: move the aim point to the robot as it stands now (sampled offsets in its current heading
        frame, same height above the ground) and recompute the speed cap of the flight time. The release point stays."""
        heading = yaw_quat(self.robot.data.root_quat_w[env_ids])
        aim = torch.zeros(len(env_ids), 3, device=self.device)
        aim[:, :2] = self._aim_b[env_ids]
        target = self.robot.data.root_pos_w[env_ids] + quat_apply(heading, aim)
        target[:, 2] = self._target_pos[env_ids, 2]
        self._target_pos[env_ids] = target
        self._flight_time[env_ids] = self._cap_flight_time(
            self._spawn_pos[env_ids], target, self._apex_flight_time[env_ids]
        )

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample a new throw, park the ball at its release point and arm the launch timer."""
        if len(env_ids) == 0:
            return
        self._arm_throw(env_ids, self.cfg.throw_delay_range)

    def _arm_throw(self, env_ids: Sequence[int], delay_range: tuple[float, float]):
        """Sample a throw, park the ball at its release point and start the wait of ``delay_range`` (s)."""
        self._sample_throw(env_ids)
        self._write_parked_state(env_ids)

        low, high = delay_range
        if self.cfg.throw_delay_log_uniform:
            self.time_until_throw[env_ids] = low * (high / low) ** torch.rand(len(env_ids), device=self.device)
        else:
            self.time_until_throw[env_ids] = sample_uniform(low, high, (len(env_ids),), self.device)
        self.time_since_throw[env_ids] = 0.0
        self._reset_catch_state(env_ids)
        self._reset_perception(env_ids)

    def _reset_catch_state(self, env_ids: Sequence[int]):
        self.secured_steps[env_ids] = 0
        self.throw_failed[env_ids] = False
        self.time_since_loss[env_ids] = 0.0
        self.confirmed[env_ids] = False
        self.confirmed_now[env_ids] = False
        self.steps_since_confirm[env_ids] = 0
        self.arm_contact[env_ids] = False
        self._steps_since_contact[env_ids] = self._NO_CONTACT
        self.hold_quality[env_ids] = 0.0
        self.support_contact[env_ids] = False
        self.forbidden_contact[env_ids] = False
        self.steps_since_palm_contact[env_ids] = 0

    def _reset_perception(self, env_ids: Sequence[int]):
        """Forget the previous throw and sample the tracker imperfections of the new one."""
        n = len(env_ids)
        cfg = self.cfg
        self._meas_valid[env_ids] = False
        self._steps_since_measurement[env_ids] = self._NO_CONTACT
        self._dropout_left[env_ids] = 0
        self.perceived_pos_b[env_ids] = 0.0
        self.perceived_vel_b[env_ids] = 0.0
        self.ball_visible[env_ids] = False
        self.steps_since_seen_flying[env_ids] = 0
        # the buffer is sized for the default (= largest) delay range; the curriculum only shrinks it
        self._obs_delay[env_ids] = torch.randint(
            cfg.obs_delay_steps_range[0], cfg.obs_delay_steps_range[1] + 1, (n,), device=self.device
        ).clamp(max=self._meas_valid.shape[1] - 1)
        self._detection_delay[env_ids] = sample_uniform(*cfg.detection_delay_range, (n,), self.device)
        self._obs_bias[env_ids] = sample_uniform(-cfg.obs_pos_bias, cfg.obs_pos_bias, (n, 3), self.device)
        self._hide_in_zone[env_ids] = torch.rand(n, device=self.device) < cfg.hide_in_catch_zone_prob
        self._meas_flying[env_ids] = False
        self._hide_lost[env_ids] = self._per_throw_flag(n, cfg.hide_lost_ball_prob)
        self._show_parked[env_ids] = self._per_throw_flag(n, cfg.show_parked_ball_prob)
        if cfg.show_parked_ball_prob > 0.0:
            self._sway_amp[env_ids] = sample_uniform(0.0, cfg.parked_ball_sway, (n, 3), self.device)
            frequency = sample_uniform(*cfg.parked_ball_sway_freq_range, (n, 1), self.device)
            self._sway_omega[env_ids] = 2.0 * math.pi * frequency
            self._sway_phase[env_ids] = sample_uniform(0.0, 2.0 * math.pi, (n, 3), self.device)
            if self._windup is not None:
                index = torch.randint(0, self._windup.shape[0], (n,), device=self.device)
                self._windup_index[env_ids] = index
                # along the throw as it is planned now, scaled to its speed (drag-free; the launch may still move
                # the aim, see aim_at_launch and the synced command)
                delta = self._target_pos[env_ids] - self._spawn_pos[env_ids]
                time = self._flight_time[env_ids].unsqueeze(1)
                speed = torch.norm((delta - 0.5 * self._gravity * time**2) / time, dim=-1)
                # the path stretches with the speed: at most by half, or a long swing leaves a thrower's reach
                self._windup_scale[env_ids] = (speed / self._windup_speed[index]).clamp(0.6, 1.5)
                self._windup_dir[env_ids] = delta[:, :2] / torch.norm(delta[:, :2], dim=-1, keepdim=True).clamp(min=1e-6)
        self.ball_lost[env_ids] = False
        self.ball_gated[env_ids] = False
        self._gate_decided[env_ids] = False
        self._zone_latch[env_ids] = False
        self._intercept_cache = None
        if cfg.flight_flag:
            # drawn only with the flag on (and after everything above), so that the random stream of the other
            # configurations stays as it was
            self.airborne[env_ids] = False
            self.ball_in_flight[env_ids] = False
            self._airborne_time[env_ids] = 0.0
            self._contact_time[env_ids] = 0.0
            self._ballistic[env_ids] = False
            self._meas_ballistic[env_ids] = False
            self._flag_now[env_ids] = False
            self._flight_end_delay[env_ids] = sample_uniform(*cfg.flight_end_delay_range, (n,), self.device)
            self._flag_mode[env_ids] = 0
            if cfg.flight_flag_error_prob > 0.0:
                draw = torch.rand(n, device=self.device)
                half = 0.5 * cfg.flight_flag_error_prob
                self._flag_mode[env_ids] = (draw < half).long() + 2 * ((draw >= half) & (draw < 2.0 * half)).long()

    def _per_throw_flag(self, n: int, prob: float) -> torch.Tensor:
        """True with probability ``prob`` for each of ``n`` throws; no random draw at 0 or 1."""
        if prob >= 1.0:
            return torch.ones(n, dtype=torch.bool, device=self.device)
        if prob <= 0.0:
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        return torch.rand(n, device=self.device) < prob

    def _write_parked_state(self, env_ids: Sequence[int]):
        """Hold the ball at its release point with zero velocity."""
        n = len(env_ids)
        root_state = torch.cat(
            [
                self._spawn_pos[env_ids],
                self._default_quat.unsqueeze(0).expand(n, -1),
                torch.zeros(n, 6, device=self.device),
            ],
            dim=1,
        )
        self.ball.write_root_state_to_sim(root_state, env_ids=env_ids)

    def _launch(self, env_ids: torch.Tensor):
        """Throw the ball from its release point so that it reaches the target after the flight time."""
        n = len(env_ids)
        if self._ball_mass is None:
            # ball mass randomization is a startup event, so the per-env masses are final here
            self._ball_mass = self.ball.root_physx_view.get_masses()[:, 0].to(self.device)
        if self.cfg.aim_at_launch:
            self._aim_at_robot(env_ids)

        throw_vel = self._solve_launch_velocity(
            self._spawn_pos[env_ids],
            self._target_pos[env_ids],
            self._flight_time[env_ids],
            self._drag_coeff[env_ids] / self._ball_mass[env_ids],
        )
        noise = self.cfg.velocity_noise
        if self.cfg.staged_easy and "velocity_noise" in self.cfg.staged_easy:
            easy = float(self.cfg.staged_easy["velocity_noise"])
            noise = (easy + self._level[env_ids] * (noise - easy)).unsqueeze(1)
        if self.cfg.unreachable_not_in_play:
            # a throw that is not in play passes where its kind puts it: with the launch noise (0.1 m/s is 6-11 cm at
            # the arrival) 15 % of the throws to the side came down in the band that is left to the continuation
            noise = noise * (~self.not_in_play[env_ids]).float().unsqueeze(1)
        throw_vel += torch.randn(n, 3, device=self.device) * noise

        root_state = torch.cat(
            [
                self._spawn_pos[env_ids],
                self._default_quat.unsqueeze(0).expand(n, -1),
                throw_vel,
                torch.zeros(n, 3, device=self.device),
            ],
            dim=1,
        )
        self.ball.write_root_state_to_sim(root_state, env_ids=env_ids)

        self.time_since_throw[env_ids] = 0.0

    def _solve_launch_velocity(
        self, start: torch.Tensor, target: torch.Tensor, flight_time: torch.Tensor, drag_per_mass: torch.Tensor
    ) -> torch.Tensor:
        """Initial velocity that reaches ``target`` from ``start`` after ``flight_time`` with gravity and drag.

        Fixed-point iteration on  p(T) = p0 + v0 T + g T²/2 + D(v0),  where D is the displacement caused by
        the drag (see :meth:`_drag_displacement`). Without drag this is the plain ballistic solution.
        """
        t = flight_time.unsqueeze(1)
        ballistic = target - start - 0.5 * self._gravity * t**2
        throw_vel = ballistic / t
        for _ in range(self.cfg.drag_solver_iterations):
            throw_vel = (ballistic - self._drag_displacement(throw_vel, flight_time, drag_per_mass)) / t
        return throw_vel

    def _drag_displacement(
        self, throw_vel: torch.Tensor, flight_time: torch.Tensor, drag_per_mass: torch.Tensor
    ) -> torch.Tensor:
        """Displacement after ``flight_time`` caused by the drag acceleration a = -(k/m) |v| v.

        D = ∫0^T (T - s) a(s) ds, evaluated with the trapezoid rule on ``drag_solver_nodes`` intervals. The
        velocity along the flight is refined by two Picard passes (gravity-only velocity, then corrected by
        the integrated drag), which is accurate to a few mm for the ball speeds here.
        """
        nodes = self.cfg.drag_solver_nodes
        times = flight_time.unsqueeze(1) * torch.linspace(0.0, 1.0, nodes + 1, device=self.device)  # (n, K+1)
        dt = (flight_time / nodes).view(-1, 1, 1)
        c = drag_per_mass.view(-1, 1, 1)
        vel_free = throw_vel.unsqueeze(1) + self._gravity * times.unsqueeze(-1)  # (n, K+1, 3)
        vel = vel_free
        for _ in range(2):
            acc = -c * torch.norm(vel, dim=-1, keepdim=True) * vel
            dv = torch.cumsum(0.5 * (acc[:, 1:] + acc[:, :-1]) * dt, dim=1)
            vel = vel_free + torch.cat([torch.zeros_like(dv[:, :1]), dv], dim=1)
        acc = -c * torch.norm(vel, dim=-1, keepdim=True) * vel
        integrand = (flight_time.unsqueeze(1) - times).unsqueeze(-1) * acc
        return (0.5 * (integrand[:, 1:] + integrand[:, :-1]) * dt).sum(dim=1)

    def _apply_drag(self, in_flight: torch.Tensor):
        """Quadratic air drag on the flying ball, held constant over the physics steps of a control step."""
        vel = self.ball.data.root_lin_vel_w
        force = -(self._drag_coeff * in_flight.float()).unsqueeze(1) * torch.norm(vel, dim=1, keepdim=True) * vel
        composer = self.ball.permanent_wrench_composer
        # reset first: it refreshes the ball orientation used to convert the world-frame force to the body frame
        composer.reset()
        composer.set_forces_and_torques(forces=force.unsqueeze(1).contiguous(), is_global=True)

    def _update_command(self):
        step_dt = self._env.step_dt

        # launch timer
        pre_throw = self.time_until_throw > 0.0
        self.time_until_throw -= step_dt
        launch_ids = (pre_throw & (self.time_until_throw <= 0.0)).nonzero(as_tuple=False).flatten()
        hold_ids = (self.time_until_throw > 0.0).nonzero(as_tuple=False).flatten()

        if len(hold_ids) > 0:
            self._write_parked_state(hold_ids)
        if len(launch_ids) > 0:
            self._launch(launch_ids)

        in_flight = self.launched
        self.time_since_throw += in_flight.float() * step_dt

        self._apply_drag(in_flight)
        self._update_catch_state(in_flight)
        self._update_perception()
        if self.cfg.rethrow_after_catch:
            self._rethrow_completed()
        if self.cfg.rethrow_after_loss:
            self._rethrow_lost()
        elif self.cfg.track_loss:
            self._detect_loss()

    def _rethrow_completed(self):
        """Several throws per episode (``rethrow_after_catch``): the ball of a completed catch is taken out of the
        hands, parked at the release point of the next throw, and the next wait starts. Run after the perception
        update, so the actor's next observation already shows no ball."""
        self.completed_now = self.catch_complete
        env_ids = self.completed_now.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        self.metrics["throws_completed"][env_ids] += 1.0
        self._arm_throw(env_ids, self.cfg.rethrow_delay_range or self.cfg.throw_delay_range)

    def _rethrow_lost(self):
        """``rethrow_after_loss``: a lost ball ends its throw, not the episode. It stays where it lies for a settle time
        (the robot has to stand and leave it alone; with ``hide_lost_ball_below`` it no longer sees it), then it is
        moved to the release point of the next throw and the next wait starts, as after a completed catch."""
        cfg = self.cfg
        self._detect_loss()
        if self.failed_now.any():
            ids = self.failed_now.nonzero(as_tuple=False).flatten()
            self._settle_left[ids] = sample_uniform(*cfg.loss_settle_range, (len(ids),), self.device)
        self._settle_left -= self.throw_failed.float() * self._env.step_dt
        env_ids = (self.throw_failed & (self._settle_left <= 0.0)).nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self._arm_throw(env_ids, cfg.rethrow_delay_range or cfg.throw_delay_range)

    def _detect_loss(self):
        """Mark the launched ball as lost once it is below ``loss_height`` or farther than ``loss_distance`` from the
        robot (``throw_failed``, ``failed_now`` on that step, metric ``throws_lost``); ``time_since_loss`` counts the
        seconds from there."""
        cfg = self.cfg
        ball = self.ball.data.root_pos_w
        ground_z = self._env.scene.env_origins[:, 2]
        away = torch.norm(ball[:, :2] - self.robot.data.root_pos_w[:, :2], dim=-1) > cfg.loss_distance
        at_floor = ball[:, 2] - ground_z < cfg.loss_height
        if cfg.floor_ends_throw:
            # on a floor with restitution a fast ball is below loss_height for less than a control step: a ball that
            # fell at the last step and rises now, this low, has met the floor in between
            vel_z = self.ball.data.root_lin_vel_w[:, 2]
            low = ball[:, 2] - ground_z < cfg.loss_bounce_height
            at_floor = at_floor | ((self._prev_ball_vel_z < -cfg.loss_bounce_speed) & (vel_z > 0.0) & low)
            self._prev_ball_vel_z = vel_z.clone()
        self.failed_now = self.launched & ~self.throw_failed & (at_floor | away)
        if self.failed_now.any():
            ids = self.failed_now.nonzero(as_tuple=False).flatten()
            self.throw_failed[ids] = True
            self.metrics["throws_lost"][ids] += 1.0
        self.time_since_loss += self.throw_failed.float() * self._env.step_dt

    def _palm_geometry(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per hand whether the ball centre lies on its palm side (``min_palm_alignment``, ``max_palm_distance``),
        shape (N, 2), and the height (m) of the ball centre above the mean height of the two palm points, shape (N,)."""
        num = self.num_envs
        hand_quat = self.robot.data.body_quat_w[:, self.hand_body_ids].reshape(-1, 4)
        palm_pos = self.robot.data.body_pos_w[:, self.hand_body_ids] + quat_apply(
            hand_quat, self._palm_points.expand(num, 2, 3).reshape(-1, 3)
        ).view(num, 2, 3)
        normal = quat_apply(hand_quat, self._palm_normals.expand(num, 2, 3).reshape(-1, 3)).view(num, 2, 3)
        ball_pos = self.ball.data.root_pos_w
        to_ball = ball_pos[:, None, :] - palm_pos
        distance = torch.norm(to_ball, dim=-1)
        alignment = torch.sum(normal * to_ball, dim=-1) / distance.clamp(min=1e-6)
        on_palm = (alignment >= self.cfg.min_palm_alignment) & (distance <= self.cfg.max_palm_distance)
        return on_palm, ball_pos[:, 2] - palm_pos[..., 2].mean(dim=-1)

    def _update_arm_contact(self, on_palm: torch.Tensor | None = None) -> torch.Tensor:
        """Update ``arm_contact`` and return per arm whether the ball touched it within the grace window.

        With ``on_palm`` (palm hold, per hand) only the hand bodies count, and only with the ball on their palm side.
        """
        if self.contact_sensor is None:
            return torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device)
        data = self.contact_sensor.data
        # (N, T, 1, M, 3) -> strongest contact per filter body over the physics steps of this control step
        forces = data.force_matrix_w_history if data.force_matrix_w_history is not None else data.force_matrix_w.unsqueeze(1)
        magnitude = torch.norm(forces, dim=-1).amax(dim=1)[:, 0]
        self._contact_magnitude = magnitude
        if on_palm is not None:
            self.arm_contact = (magnitude[:, self._hand_columns] > self.cfg.contact_force_threshold) & on_palm
        else:
            self.arm_contact = torch.stack(
                [
                    magnitude[:, columns].amax(dim=-1) > self.cfg.contact_force_threshold
                    for columns in self._contact_columns
                ],
                dim=-1,
            )
        self._steps_since_contact = torch.where(
            self.arm_contact, torch.zeros_like(self._steps_since_contact), self._steps_since_contact + 1
        )
        if self._torso_column is not None:
            self.torso_force = magnitude[:, self._torso_column]
        return self._steps_since_contact <= self.cfg.contact_grace_steps

    def _hold_point_b(self) -> torch.Tensor | None:
        """Hold point per env (N, 3), relative to the root in its yaw frame; ``None`` without one."""
        if self._fixed_hold_point is None:
            return None
        return self._fixed_hold_point.expand(self.num_envs, 3)

    def _apply_contact_map(self, on_palm: torch.Tensor) -> torch.Tensor:
        """Per env whether the contacts of this control step obey the rules of the phase (``contact_map``); sets
        ``support_contact`` and ``forbidden_contact``. Catching = launch until the confirmation, holding = after it."""
        cfg = self.cfg
        magnitude, threshold = self._contact_magnitude, cfg.contact_force_threshold
        # arm parts other than the palms: a hand touching off its palm side, forearm and wrist links
        arm_support = ((magnitude[:, self._hand_columns] > threshold) & ~on_palm).any(dim=-1)
        if len(self._support_columns) > 0:
            arm_support |= (magnitude[:, self._support_columns] > threshold).any(dim=-1)
        forbidden = self.torso_force > cfg.max_torso_force_holding
        if len(self._forbidden_columns) > 0:
            forbidden |= (magnitude[:, self._forbidden_columns] > threshold).any(dim=-1)
        # catching: only the palms count, the torso may be touched lightly; holding: support allowed (the palms must
        # still carry the ball, which the catch check asks anyway)
        catching_ok = ~arm_support & (self.torso_force <= cfg.max_torso_force_catching)
        ok = ~forbidden & (self.confirmed | catching_ok)
        self.support_contact = (arm_support | (self.torso_force > threshold)) & ~forbidden & self.launched
        self.forbidden_contact = forbidden & self.launched
        return ok

    def _update_catch_state(self, in_flight: torch.Tensor):
        """Track consecutive steps where the ball counts as held in the arms.

        Held := ball in the catch box (root yaw frame; with ``hold_radius``: within that distance of the hold point),
        slow relative to the root, above ground and touching the arms (with ``palm_hold``: both palms, ball above
        them; with ``contact_map``: and no contact the phase rules out) — gated by ``in_flight`` so a parked
        (pre-throw) ball never counts.
        """
        cfg = self.cfg
        if cfg.unreachable_not_in_play:
            in_flight = in_flight & ~self.not_in_play
        if cfg.floor_ends_throw:
            # the attempt is over once the ball was lost (at the floor, or flown past): nothing counts as held after it
            in_flight = in_flight & ~self.throw_failed
        ball_pos = self.ball.data.root_pos_w
        ball_vel = self.ball.data.root_lin_vel_w
        root_pos = self.robot.data.root_pos_w

        ball_b = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), ball_pos - root_pos)
        in_zone = torch.all((ball_b >= self._catch_zone_lo) & (ball_b <= self._catch_zone_hi), dim=-1)
        self._in_zone = in_zone  # the catch box also decides where the arms occlude the ball (perception)
        rel_speed = torch.norm(ball_vel - self.robot.data.root_lin_vel_w, dim=-1)
        if cfg.palm_hold:
            on_palm, above_palms = self._palm_geometry()
            recent_contact = self._update_arm_contact(on_palm)
            touching = recent_contact.all(dim=-1) & (above_palms >= cfg.min_ball_above_palms)
        else:
            recent_contact = self._update_arm_contact()
            touching = recent_contact.all(dim=-1) if cfg.require_both_arms else recent_contact.any(dim=-1)

        hold_point = self._hold_point_b()
        if hold_point is not None:
            self.hold_distance = torch.norm(ball_b - hold_point, dim=-1)
        if cfg.hold_radius is not None:
            if hold_point is None:
                raise ValueError("BallCommandCfg.hold_radius needs a hold point (hold_point or the clips' hold points)")
            in_hold_zone = self.hold_distance <= cfg.hold_radius
        else:
            in_hold_zone = in_zone

        secured = (
            in_flight
            & in_hold_zone
            & (rel_speed < cfg.secure_rel_vel)
            & (ball_pos[:, 2] > cfg.secure_min_height)
            & touching
        )
        if cfg.contact_map:
            contacts_ok = self._apply_contact_map(on_palm)
            secured &= contacts_ok
            palms = recent_contact.float().mean(dim=-1) * (above_palms / cfg.palm_support_height).clamp(0.0, 1.0)
            if hold_point is not None:
                zone = torch.exp(-torch.square(self.hold_distance) / cfg.hold_sigma**2)
            else:
                zone = in_zone.float()
            self.hold_quality = palms * zone * contacts_ok.float() * in_flight.float()
        elif cfg.max_torso_force is not None:
            secured &= self.torso_force <= cfg.max_torso_force  # held, not squeezed against the body
        self.secured_steps = torch.where(secured, self.secured_steps + 1, torch.zeros_like(self.secured_steps))
        palm_now = in_flight & self.arm_contact.any(dim=-1)
        self.steps_since_palm_contact += ((self.steps_since_palm_contact > 0) | palm_now).long()
        # confirmation once per throw; the hold phase runs on even if the secured streak breaks (a drop ends it)
        self.confirmed_now = ~self.confirmed & (self.secured_steps >= self.cfg.secure_steps)
        self.steps_since_confirm += self.confirmed.long()
        self.confirmed |= self.confirmed_now

        hands_mid = self.robot.data.body_pos_w[:, self.hand_body_ids].mean(dim=1)
        self.metrics["hand_ball_distance"] = torch.norm(ball_pos - hands_mid, dim=-1)
        self.metrics["ball_in_catch_zone"] = in_zone.float()
        self.metrics["ball_arm_contact"] = self.arm_contact.float().mean(dim=-1)
        self.metrics["ball_torso_force"] = self.torso_force
        self.metrics["hold_distance"] = self.hold_distance
        self.metrics["hold_quality"] = self.hold_quality
        self.metrics["ball_forbidden_contact"] = self.forbidden_contact.float()

    def _update_perception(self):
        """Update the ball estimate the robot gets from the VICON pipeline (see the class docstring)."""
        cfg = self.cfg
        n = self.num_envs
        heading = yaw_quat(self.robot.data.root_quat_w)
        pos_b = quat_apply_inverse(heading, self.ball.data.root_pos_w - self.robot.data.root_pos_w)
        vel_b = quat_apply_inverse(heading, self.ball.data.root_lin_vel_w)

        # a lost ball (fallen below a height or flown beyond a distance) is no longer reported for this throw, as the
        # live pipeline would stop at that point; the robot then sees no ball, as while it waits
        if cfg.hide_lost_ball_below is not None or cfg.hide_lost_ball_beyond is not None:
            lost = torch.zeros_like(self.ball_lost)
            if cfg.hide_lost_ball_below is not None:
                ground_z = self._env.scene.env_origins[:, 2]
                lost |= self.ball.data.root_pos_w[:, 2] - ground_z < cfg.hide_lost_ball_below
            if cfg.hide_lost_ball_beyond is not None:  # only after the planned arrival: releases lie up to 5 m away
                past = self.time_since_throw > self._flight_time
                lost |= past & (torch.norm(pos_b[:, :2], dim=-1) > cfg.hide_lost_ball_beyond)
            self.ball_lost |= self.launched & lost & self._hide_lost

        # what the tracker measures now; dropouts come in bursts of 1..obs_dropout_max_steps control steps
        flying = self.launched & (self.time_since_throw >= self._detection_delay) & ~self.ball_lost
        detected = flying
        if cfg.show_parked_ball_prob > 0.0:
            # the ball before the throw (show_parked_ball_prob): held in the thrower's hand, swaying slowly
            parked = (~self.launched & self._show_parked).unsqueeze(1)
            # its own clock: the synced command of Unified does not count time_until_throw down
            self._sway_clock += self._env.step_dt
            angle = self._sway_omega * self._sway_clock + self._sway_phase
            offset = self._sway_amp * torch.sin(angle)
            offset_vel = self._sway_amp * self._sway_omega * torch.cos(angle)
            if self._windup is not None:
                windup, windup_vel = self._windup_offset(heading)
                offset, offset_vel = offset + windup, offset_vel + windup_vel
            pos_b = torch.where(parked, pos_b + offset, pos_b)
            vel_b = torch.where(parked, vel_b + offset_vel, vel_b)
            detected = flying | parked.squeeze(1)
            if cfg.report_through_release:
                # a ball tracked in the hand stays tracked through the release: no gap of the detection delay
                detected = detected | (self._show_parked & self.launched & ~self.ball_lost)
        burst_start = (self._dropout_left == 0) & (torch.rand(n, device=self.device) < cfg.obs_dropout_prob)
        burst_length = torch.randint(1, cfg.obs_dropout_max_steps + 1, (n,), device=self.device)
        self._dropout_left = torch.where(burst_start, burst_length, self._dropout_left)
        in_zone = self._in_zone
        if cfg.hide_after_catch_zone:
            # once in the box, hidden for the rest of the throw (Phillip's deploy term), not only while inside
            # ... for the throws whose lost ball is hidden anyway (``hide_lost_ball_prob``): every throw in play
            # passes the box, so the latch alone would hide the missed ball in half of the throws that are to show it
            self._zone_latch |= self._in_zone & self.launched
            in_zone = in_zone | (self._zone_latch & self._hide_lost)
        occluded = (self._dropout_left > 0) | (self._hide_in_zone & in_zone)
        self._dropout_left = (self._dropout_left - 1).clamp(min=0)
        self._meas_index = (self._meas_index + 1) % self._meas_valid.shape[1]
        self._meas_pos_b[:, self._meas_index] = pos_b
        self._meas_vel_b[:, self._meas_index] = vel_b
        self._meas_valid[:, self._meas_index] = detected & ~occluded
        self._meas_flying[:, self._meas_index] = flying
        if cfg.flight_flag:
            self._meas_ballistic[:, self._meas_index] = self._update_flight_flag(detected)

        # what reaches the robot: the measurement of ``delay`` steps ago, noisy and biased
        env_ids = torch.arange(n, device=self.device)
        read = (self._meas_index - self._obs_delay) % self._meas_valid.shape[1]
        valid = self._meas_valid[env_ids, read]
        pos_noise = torch.randn(n, 3, device=self.device) * cfg.obs_pos_noise_std
        meas_pos = self._meas_pos_b[env_ids, read] + self._obs_bias + pos_noise
        if cfg.obs_vel_fd_dt is None:
            meas_vel = self._meas_vel_b[env_ids, read] + torch.randn(n, 3, device=self.device) * cfg.obs_vel_noise_std
        else:
            # the difference of this position measurement and one obs_vel_fd_dt earlier: both carry the position
            # noise, so the velocity noise is sqrt(2) * obs_pos_noise_std / obs_vel_fd_dt and goes with the position's
            previous = torch.randn(n, 3, device=self.device) * cfg.obs_pos_noise_std
            meas_vel = self._meas_vel_b[env_ids, read] + (pos_noise - previous) / cfg.obs_vel_fd_dt

        # catchability gate: decided once, on the first measurement of the flying ball that reaches the robot; a gated
        # throw is never reported from then on
        if cfg.gate_max_deviation is not None:
            first = valid & self._meas_flying[env_ids, read] & ~self._gate_decided
            if first.any():
                ids = first.nonzero(as_tuple=False).flatten()
                # the pipeline knows the ball's nominal drag, not the per-throw drag and mass of the randomization
                drag_per_mass = 0.5 * cfg.air_density * cfg.gate_drag_coefficient * self._ball_area / float(
                    self._ball_mass.mean()
                )
                gate_vel = meas_vel[ids]
                if cfg.obs_vel_fd_dt is not None:
                    # the difference of two samples (0.85 m/s of noise) would hide more than half of the catchable
                    # throws: the gate is taken to fit the detection window, with the first contract's noise
                    gate_vel = self._meas_vel_b[env_ids, read][ids] + (
                        torch.randn(len(ids), 3, device=self.device) * cfg.obs_vel_noise_std
                    )
                miss = closest_catchable_approach(
                    meas_pos[ids], gate_vel, self._gate_center, cfg.gate_height_range, drag_per_mass
                )
                gated_now = miss > cfg.gate_max_deviation
                self.ball_gated[ids] = gated_now
                self._gate_decided[ids] = True
                self.metrics["throws_gated"][ids] += gated_now.float()
            valid = valid & ~self.ball_gated

        # missing measurement: coast on the last estimate with the ballistic model
        self._steps_since_measurement = torch.where(
            valid, torch.zeros_like(self._steps_since_measurement), self._steps_since_measurement + 1
        )
        coast_t = (self._steps_since_measurement.float() * self._env.step_dt).unsqueeze(1)
        coast_pos = self._last_pos_b + self._last_vel_b * coast_t + 0.5 * self._gravity * coast_t**2
        coast_vel = self._last_vel_b + self._gravity * coast_t
        if cfg.coast_only_in_flight:
            # a ball that is not flagged as flying and was reported slow (held, lying) does not fall while a
            # measurement is missing: its last value stands (the flag is the one of the last measurement that
            # arrived). A fast one is bridged as before: between the launch and its flag the ball already flies
            slow = torch.norm(self._last_vel_b, dim=-1, keepdim=True) < cfg.coast_hold_max_speed
            hold = ~self._flag_now.unsqueeze(1) & slow
            coast_pos = torch.where(hold, self._last_pos_b, coast_pos)
            coast_vel = torch.where(hold, self._last_vel_b, coast_vel)
        self._last_pos_b = torch.where(valid.unsqueeze(1), meas_pos, self._last_pos_b)
        self._last_vel_b = torch.where(valid.unsqueeze(1), meas_vel, self._last_vel_b)

        self.ball_visible = self._steps_since_measurement <= cfg.max_coast_steps
        visible = self.ball_visible.unsqueeze(1).float()
        self.perceived_pos_b = torch.where(valid.unsqueeze(1), meas_pos, coast_pos) * visible
        self.perceived_vel_b = torch.where(valid.unsqueeze(1), meas_vel, coast_vel) * visible
        # from the first measurement of the flying ball that arrives, the robot can know of the throw
        seen_now = valid & self._meas_flying[env_ids, read]
        self.steps_since_seen_flying += ((self.steps_since_seen_flying > 0) | seen_now).long()
        if cfg.flight_flag:
            # the flag travels with its measurement; a coasted estimate keeps the last one
            self._flag_now = torch.where(valid, self._meas_ballistic[env_ids, read], self._flag_now)
            self.ball_in_flight = self._flag_now & self.ball_visible
        self._intercept_cache = None

    def _windup_offset(self, heading: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the thrower's hand holds the ball relative to the release point, and how fast it moves, in the
        root's yaw frame: the throw's recorded wind-up path (``windup_paths``), scaled to the throw's speed, read at
        the control steps left until the launch. Long before the launch that is the path's first point, where the
        hand rests; in the last steps the ball swings into the release point, which the path reaches at the launch."""
        step_dt = self._env.step_dt
        last = self._windup.shape[1] - 1
        # control steps until the launch step (the tolerance keeps float noise at whole steps from adding one)
        steps_left = torch.ceil(self.time_to_launch / step_dt - 1e-4).long()
        frame = (last - steps_left).clamp(0, last)
        scale = self._windup_scale.unsqueeze(1)
        point = self._windup[self._windup_index, frame] * scale
        before = self._windup[self._windup_index, (frame - 1).clamp(min=0)] * scale
        velocity = (point - before) / step_dt
        along = self._windup_dir
        left = torch.stack([-along[:, 1], along[:, 0]], dim=-1)

        def to_yaw_frame(local: torch.Tensor) -> torch.Tensor:
            world_xy = local[:, 0:1] * along + local[:, 1:2] * left
            return quat_apply_inverse(heading, torch.cat([world_xy, local[:, 2:3]], dim=-1))

        return to_yaw_frame(point), to_yaw_frame(velocity)

    def _update_flight_flag(self, detected: torch.Tensor) -> torch.Tensor:
        """``flight_flag``: update ``airborne`` and return what the pipeline says about this step's measurement: is
        the ball in free flight?

        The pipeline is taken to test the last measurements for a ballistic path. Its judgement begins once the
        launched ball has touched nothing for the detection delay of the throw (the window of the fit; at the release
        this is when the ball is first reported, as before), and ends once the ball has been in contact for
        ``flight_end_delay_range`` without a break (caught, lying, rolling), counted in physics steps. A bounce is
        shorter than that, so a ball bouncing on the floor or off a palm keeps its flag. In the share ``flight_flag_error_prob`` of the throws the flag is wrong for the whole
        throw: in one half every reported ball counts as flying (also the one in the thrower's hand or on the floor),
        in the other none does.
        """
        cfg = self.cfg
        step_dt = self._env.step_dt
        launched = self.launched
        if self.contact_sensor is not None:
            # net contact force on the ball from everything (arms, torso, ground), strongest over the physics steps
            data = self.contact_sensor.data
            net = data.net_forces_w_history if data.net_forces_w_history is not None else data.net_forces_w.unsqueeze(1)
            in_contact = torch.norm(net, dim=-1)[:, :, 0] > cfg.contact_force_threshold  # (n, T), newest step first
            touching = in_contact.any(dim=1)
            # the contact that is still on at the end of this control step: its physics steps, and whether it
            # covered the whole control step (then it goes on from the step before)
            self._contact_run_s = torch.cumprod(in_contact.long(), dim=1).sum(dim=1).float() * (
                step_dt / in_contact.shape[1]
            )
            self._contact_whole = in_contact.all(dim=1)
        else:
            touching = torch.zeros_like(launched)
        self.airborne = launched & ~touching
        zero = torch.zeros_like(self._airborne_time)
        self._airborne_time = torch.where(self.airborne, self._airborne_time + step_dt, zero)
        # length of the contact in physics steps, not in control steps: a bounce (one physics step in PhysX, 8-14 ms
        # in MuJoCo's soft contact) then never reaches the end delay, whichever control steps it falls into
        contact = torch.where(self._contact_whole, self._contact_time + self._contact_run_s, self._contact_run_s)
        self._contact_time = torch.where(launched, contact, zero)
        begins = self._airborne_time >= self._detection_delay
        ends = (self._contact_time >= self._flight_end_delay) | ~launched
        self._ballistic = (self._ballistic | begins) & ~ends
        flag = torch.where(self._flag_mode == 1, detected, self._ballistic)
        return flag & (self._flag_mode != 2)

    def _set_debug_vis_impl(self, debug_vis: bool):
        pass


@configclass
class BallCommandCfg(CommandTermCfg):
    """Configuration for the single-throw ball command.

    Defaults are the FINAL throw distribution (the curriculum starts from easier values).
    """

    class_type: type = BallCommand

    asset_name: str = MISSING

    hand_body_names: list[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    """Bodies whose midpoint is the reach target (shaping metric; later: palm links of the dexterous hands)."""

    contact_sensor_name: str | None = "ball_contact"
    """Contact sensor on the ball, filtered against the arm links whose names start with ``left_`` / ``right_``.
    ``None`` drops the contact condition from the catch check."""

    # ── throw generation: underhand lob, heading frame of the robot. Calibrated on 12 VICON throws of the
    #    2026-07-06 mocap session (release ≈3.1 m from the catcher at 0.93–1.10 m, apex 1.76–2.03 m, flight
    #    0.69–0.86 s); distance and direction ranges from mjlab (interim report ch. 9.4) ──
    throw_delay_range: tuple[float, float] = (0.5, 1.5)
    """Time (s) after reset before the ball is launched. The ball is parked at the release point in the
    meantime (invisible to the actor, see the perception model): the robot has to stand and wait."""

    throw_delay_log_uniform: bool = False
    """Sample the throw delay log-uniformly instead of uniformly (lower bound > 0). For (0.5, 8) s the median is 2 s
    and a quarter of the throws come after more than 4 s: long waits are trained without halving the throws per
    training step."""

    throw_distance_range: tuple[float, float] = (2.0, 5.0)
    """Horizontal distance (m) of the release point from the robot root (mjlab: 2 m -> 5 m; VICON throws ≈3.1 m)."""

    throw_direction_range: tuple[float, float] = (-math.radians(75.0), math.radians(75.0))
    """Azimuth (rad) of the release point around the robot heading, positive = robot's left
    (mjlab: ±15° -> ±75°)."""

    release_height_range: tuple[float, float] = (0.85, 1.2)
    """Release height (m) above the ground (VICON throws: 0.93–1.10 m)."""

    target_forward_range: tuple[float, float] = (0.3, 0.4)
    """Aim point distance (m) in front of the robot root (LocoMuJoCo: 0.35 m)."""

    target_lateral_range: tuple[float, float] = (-0.1, 0.1)
    """Aim point lateral offset (m). Curriculum variable."""

    target_height_range: tuple[float, float] = (0.8, 1.05)
    """Aim point height (m) above the ground, in front of the belly (LocoMuJoCo: 0.8–1.05 m)."""

    apex_height_range: tuple[float, float] = (1.75, 2.1)
    """Apex height (m) above the ground of the lob (VICON throws: 1.76–2.03 m). Sets the flight time
    (here 0.71–1.02 s) and thereby the throw speed for the sampled distance."""

    velocity_noise: float = 0.1
    """Std (m/s) of Gaussian noise added per axis to the launch velocity."""

    # ── success-gated widening of the throws (Advanced-E): with a ``*_hard`` range set, each throw draws a level in
    #    [0, ``difficulty``] and interpolates both bounds from the easy range to the hard one; ``difficulty`` is set by
    #    the curriculum ``mdp.success_gated_difficulty`` (target "throws") ──
    difficulty: float = 0.0
    """Difficulty in [0, 1] of the staged ranges (0: the easy ranges only). Set at runtime by the curriculum."""

    level_frontier_share: float = 0.0
    """Share of the throws whose level is ``difficulty`` itself instead of uniform in [0, ``difficulty``]. A level
    widens a range, and the throw is then drawn inside it, so with uniform levels alone the far end stays rare even at
    difficulty 1: releases beyond 3.75 m are 12 % of Unified 7's throws against 42 % with every throw at level 1,
    which is what an evaluation throws. 0: uniform levels only (Advanced-E)."""

    staged_easy: dict | None = None
    """Easy values of further fields that are staged per throw (the curriculum ``mdp.throw_difficulty`` of Unified 7
    sets it): ``throw_distance_range``, ``throw_direction_range`` and ``velocity_noise``. A throw at level l draws from
    the range (or uses the noise) that lies the share l of the way from the easy value here to the field's own value.
    None: the fields as they are."""

    target_forward_range_hard: tuple[float, float] | None = None
    """Aim point distance (m) in front of the root at difficulty 1. None: not staged."""

    target_lateral_range_hard: tuple[float, float] | None = None
    """Aim point lateral offset (m) at difficulty 1. None: not staged."""

    target_height_range_hard: tuple[float, float] | None = None
    """Aim point height (m) above the ground at difficulty 1. None: not staged."""

    apex_height_range_hard: tuple[float, float] | None = None
    """Apex height (m) above the ground at difficulty 1: lower = flatter and faster, higher = steeper and slower.
    None: not staged."""

    max_horizontal_speed: float | None = None
    """Upper bound (m/s) of the mean horizontal speed of a throw: a flat lob over a long distance gets a longer flight
    (a higher arc) instead. None: no bound."""

    frontal_share: float = 0.0
    """Share of the throws released from the front (``frontal_distance_range``, ``frontal_direction_range``) instead
    of ``throw_distance_range`` / ``throw_direction_range``: the recorded throws came from 2.8-3.3 m straight ahead
    (spec Section 11, item 13)."""

    frontal_distance_range: tuple[float, float] = (2.0, 4.0)
    """Release distance (m) of the frontal throws."""

    frontal_direction_range: tuple[float, float] = (-math.radians(30.0), math.radians(30.0))
    """Release azimuth (rad) of the frontal throws."""

    # ── air drag (matters for a light 15 cm ball: ~0.3 m shorter over a real 3 m throw) ──
    air_density: float = 1.2
    """Air density (kg/m³)."""

    drag_coefficient_range: tuple[float, float] = (0.3, 0.45)
    """Drag coefficient of the ball, sampled per throw. The VICON throws fit k/m = 0.030–0.040 1/m, i.e.
    c_d ≈ 0.32–0.42 for the ∅15 cm / 112 g ball. (0, 0) disables drag."""

    drag_solver_iterations: int = 3
    """Fixed-point iterations for the drag-compensated launch velocity."""

    drag_solver_nodes: int = 16
    """Trapezoid intervals used to integrate the drag over the flight (16: aim error < 1 cm vs. RK4)."""

    # ── catch detection ──
    catch_zone_x: tuple[float, float] = (0.0, 0.6)
    catch_zone_y: tuple[float, float] = (-0.35, 0.35)
    catch_zone_z: tuple[float, float] = (-0.3, 0.5)
    """Catch box (m) in the robot's yaw frame relative to the root: in front of the torso, from below the
    belly up to the chest (excludes balls held to the side or above the head)."""

    secure_rel_vel: float = 0.5
    """Max ball speed (m/s) relative to the robot root for the ball to count as held."""

    secure_min_height: float = 0.5
    """Min ball height (m) for the ball to count as held (excludes balls on the ground)."""

    require_both_arms: bool = True
    """Two-arm catch: the ball must touch the left AND the right arm."""

    palm_hold: bool = False
    """The ball counts as held only in both palms, from below (as in Phillip's g1-catch): each hand of
    ``hand_body_names`` ([left, right], bodies of the contact sensor) touches it with the ball centre on its palm side
    (``min_palm_alignment``) within ``max_palm_distance`` of its palm point, and the ball centre is at least
    ``min_ball_above_palms`` above the mean height of the palm points. Contacts of the other arm links (forearm, wrist)
    count for nothing, also in ``arm_contact`` (reward ``ball_arm_contact``); ``require_both_arms`` is implied.
    False: any contact of the sensor's arm links counts."""

    palm_points: tuple = rubber_hand.PALM_POINTS
    """Palm centre (m) of the [left, right] hand in its body frame (rubber hand of the G1)."""

    palm_normals: tuple = rubber_hand.PALM_NORMALS
    """Normal out of the [left, right] palm in its body frame."""

    min_palm_alignment: float = 0.5
    """Min cosine between the palm normal and the direction from the palm point to the ball centre (0.5: 60°). At the
    recorded catches of the clips the worse hand reaches 0.78 (median)."""

    max_palm_distance: float = 0.18
    """Max distance (m) from each palm point to the ball centre (ball radius 0.075)."""

    min_ball_above_palms: float = 0.02
    """Min height (m) of the ball centre above the mean height of the two palm points. At the recorded catches of the
    clips the catch point is 0.049 m above them (median); 79 % of the clips meet this and ``min_palm_alignment``."""

    contact_force_threshold: float = 0.1
    """Min normal force (N) between ball and an arm link that counts as contact (ball weight ≈ 1.1 N)."""

    torso_body_name: str | None = None
    """Filter body of the contact sensor that is the torso; needed for ``max_torso_force``."""

    max_torso_force: float | None = None
    """A ball pressed against the torso harder than this (N) does not count as held. Resting against the belly is
    allowed; clamping the ball to the chest (Phase 2 baseline 236 N, Unified runs 196-233 N) is not a catch with the
    arms. ``None``: no limit. Not used with ``contact_map`` (see there)."""

    # ── hold definition (since 2026-11-01): held = both palms carry the ball, where the human holds it, and nothing
    #    else carries it (concept: H-ReACT/analysis/2026-11-01_festhalten_haltung/konzept.md, outside the repo) ──
    hold_point: tuple[float, float, float] | None = None
    """Hold point (m) relative to the root in the root's yaw frame: where the ball is held. A fixed point here
    (``motion_data.G1_HOLD_POINT``); :class:`SyncedBallCommand` uses each clip's own hold point (``catch_data``)."""

    hold_radius: float | None = None
    """The ball counts as held only within this distance (m) of the hold point, instead of inside the catch box (which
    stays for the occlusion of the perception model). ``None``: catch box. Curriculum variable."""

    hold_sigma: float = 0.10
    """Width (m) of the kernel exp(-d²/σ²) of the distance d to the hold point in ``hold_quality``."""

    contact_map: bool = False
    """Which body parts may touch the ball, by phase (needs ``palm_hold`` and ``torso_body_name``):

    - palms (a hand touching the ball on its palm side): wanted, both required;
    - support: the other arm links of the sensor (forearm, wrist), a hand touching the ball off its palm side, and the
      torso up to ``max_torso_force_catching`` while catching / ``max_torso_force_holding`` while holding. While
      catching (launch until the confirmation) a support contact makes the step not held; while holding (after the
      confirmation) it may support the ball as long as both palms carry it;
    - forbidden: ``forbidden_body_names`` and the torso above ``max_torso_force_holding``: never held, flagged in
      ``forbidden_contact`` (reward ``ball_body_contact``).

    A rule that does not count a step instead of punishing it keeps holding the ball always worth more than dropping
    it. ``max_torso_force`` is not used then."""

    forbidden_body_names: list[str] = []
    """Filter bodies of the contact sensor whose contact with the ball is forbidden (upper arms, shoulders)."""

    max_torso_force_catching: float = 5.0
    """``contact_map``: torso force (N) up to which the ball may lean on the body while catching (launch until the
    confirmation)."""

    max_torso_force_holding: float = 10.0
    """``contact_map``: torso force (N) up to which the belly may support the ball while holding; above it the contact
    is forbidden in both phases (the fifth Unified run pressed the ball against chest and shoulder with 20 N)."""

    palm_support_height: float = 0.04
    """Height (m) of the ball centre above the mean palm height at which the palm part of ``hold_quality`` reaches 1
    (0 at palm height; the reference holds the ball about 0.05 m above its palms)."""

    contact_grace_steps: int = 5
    """A contact within the last N control steps still counts (rolling or bouncing ball)."""

    secure_steps: int = 50
    """Consecutive held steps for a confirmed catch (50 steps = 1.0 s at 50 Hz; 0.5 s counted balls
    that rolled off afterwards). Curriculum variable."""

    hold_after_catch_s: float = 0.0
    """Hold phase (s) after the confirmed catch before the throw counts as completed (``catch_complete``, the
    ``ball_caught`` termination). A drop during it ends the episode as a failure. 0 = completed at the confirmation."""

    rethrow_after_catch: bool = False
    """Several throws per episode, as on the real robot: a completed catch (``catch_complete``) takes the ball out of
    the hands (it is moved to the release point of the next throw, a simplification of the person taking it) and arms
    the next throw, which then waits ``rethrow_delay_range``. The episode ends only by a failure (dropped, missed, fall)
    or the time-out, so the ``ball_caught`` termination must be off (it would never see the completed catch). Not
    supported by :class:`SyncedBallCommand` (its throws follow the clip)."""

    rethrow_delay_range: tuple[float, float] | None = None
    """Wait (s) before a throw that follows a completed catch: the thrower takes the ball, walks back and throws again.
    Sampled like ``throw_delay_range`` (log-uniform with ``throw_delay_log_uniform``). None: ``throw_delay_range``."""

    rethrow_after_loss: bool = False
    """A lost ball ends its throw, not the episode (Advanced-S): it stays where it lies for ``loss_settle_range``,
    then the next throw is armed with ``rethrow_delay_range``. Use with the ``ball_dropped`` and ``ball_missed``
    terminations off; then only a fall or the time-out ends the episode."""

    track_loss: bool = False
    """Mark a lost ball (``throw_failed``, ``failed_now``, ``time_since_loss``) without arming the next throw (the
    seventh Unified run: the next motion cycle brings it). With the termination ``mdp.ball_lost_since`` the episode ends
    a while after the loss instead of at once, so the robot first has to stand next to the lost ball."""

    loss_height: float = 0.1
    """``rethrow_after_loss``: the ball is lost below this height (m above the ground), as ``ball_dropped``."""

    loss_distance: float = 6.0
    """``rethrow_after_loss``: the ball is lost farther than this (m, horizontal) from the robot, as ``ball_missed``."""

    floor_ends_throw: bool = False
    """A ball that has met the floor ends its catch attempt, whatever it does after that (decision of 2026-12-02: a
    ball that bounces once and could then still be caught is no case). With ``track_loss`` or ``rethrow_after_loss``:

    - the loss is also marked when the ball bounced off the floor between two control steps (it fell faster than
      ``loss_bounce_speed`` at the last step and rises now, below ``loss_bounce_height``). On a floor with restitution
      a ball at 5 m/s is below ``loss_height`` for 10 ms, half a control step; on the floor without restitution of the
      tasks before it stayed there;
    - a lost throw cannot be secured or confirmed any more (without this, a ball that came back up into the hands
      still counted);
    - a catch that was confirmed and then lost in the hold phase is not complete (``catch_complete``). Where a loss
      ends the episode only later (``track_loss`` with ``mdp.ball_lost_since``), the hold time of 3 s otherwise runs
      out before the 3 s after the loss, and the dropped ball ends the episode as caught.

    False: the loss only by ``loss_height`` and ``loss_distance``, and it blocks neither the confirmation nor the
    completion."""

    loss_bounce_height: float = 0.3
    """``floor_ends_throw``: a bounce counts as one off the floor below this height (m above the ground). A ball
    leaving the floor at 6 m/s is 0.2 m high one control step later; the hands do not get below 0.55 m."""

    loss_bounce_speed: float = 0.5
    """``floor_ends_throw``: the ball must have fallen at least this fast (m/s) at the step before."""

    loss_settle_range: tuple[float, float] = (1.0, 3.0)
    """``rethrow_after_loss``: time (s) the lost ball stays where it lies before the next throw is armed."""

    unreachable_share: float = 0.0
    """Share of the throws aimed beyond the arms' reach (lateral offset from ``unreachable_lateral_range``, either side)
    that the robot has to let go without falling (Advanced-S)."""

    unreachable_lateral_range: tuple[float, float] = (0.6, 1.0)
    """Lateral distance (m) of the aim point of an unreachable throw from the root, to the left or right."""

    unreachable_kinds: tuple = ("lateral",)
    """Ways an unreachable throw misses, one drawn per such throw. Each fixes part of the aim point, seen from the
    robot (its heading frame; in Unified at the launch), and leaves the rest as the throw has it:

    - ``"lateral"``: ``unreachable_lateral_range`` to either side of the root.
    - ``"short"``: the ball meets the floor ``unreachable_short_range`` in front of the root at the time it was due
      at the hands, a throw with too little in it. It then bounces on towards the feet.
    - ``"over"``: the ball passes ``unreachable_over_back_range`` behind the root at ``unreachable_over_height_range``
      above the ground, over the head, and comes down behind the robot.

    Advanced-S has the lateral ones only; Unified 7 all three (the dive after a ball beyond reach was measured
    sideways, but a throw can miss in every direction). The G1's palms reach about 0.5 m from the shoulder joints,
    which stand 1.07 m high: 1.57 m overhead."""

    unreachable_short_range: tuple[float, float] = (0.6, 1.2)
    """``"short"``: where the ball meets the floor, this far in front of the root (m)."""

    unreachable_over_height_range: tuple[float, float] = (1.9, 2.5)
    """``"over"``: the height above the ground (m) at which the ball passes behind the robot."""

    unreachable_over_back_range: tuple[float, float] = (0.4, 0.9)
    """``"over"``: how far behind the root (m) the ball is at that height."""

    unreachable_not_in_play: bool = False
    """An unreachable throw is no throw to catch (Unified 7): it cannot be confirmed or held, the approach rewards
    are zero for it (``not_in_play``), and the terminations and curricula that read ``not_in_play`` do not count its
    loss as a failure. So nothing pays for going after it, and letting it go costs nothing. Such a throw is launched
    without ``velocity_noise``, so that it passes where its kind puts it."""

    windup_paths: list | None = None
    """The thrower's wind-up before a throw whose ball is reported already in the hand (``show_parked_ball_prob``):
    recorded paths from ``motion_data.windup_paths`` (per path ``path``, the ball's offsets from the release point at
    the control steps before the release as [along the throw, to its left, up], and ``release_speed``). Each such
    throw draws one path, turns it into the direction of the throw and scales it to its speed. The reported ball then
    rests at the path's first point (the hand, about 0.4 m behind and 0.2 m below the release point), sways there,
    and swings along the path into the release during its last 0.5 s. Only the report moves; the simulated ball waits
    at the release point. None: the reported ball sways around the release point."""

    report_through_release: bool = False
    """A ball that was reported before the launch stays reported through the release. False: like every throw it is
    reported only once the detection delay has passed, which leaves a gap that a tracker following the ball in the
    hand would not have."""

    aim_at_launch: bool = False
    """Aim each throw at the robot as it stands at the launch (Advanced-S), as a thrower aims where the robot is when
    they throw. The aim point keeps its sampled offsets in the heading frame and its height above the ground, the
    release point stays. Off: the throw is aimed where the robot stood when the wait began (up to 8 s earlier), so
    pushes and drift during the wait shift where it arrives relative to the robot (Advanced-D: 37 % of the throws
    outside the trained ranges)."""

    # ── perception: how the robot gets the ball from the VICON pipeline (actor observations only).
    #    Dropout and noise values are calibrated on the same 12 VICON throws ──
    detection_delay_range: tuple[float, float] = (0.04, 0.12)
    """Time (s) after the release until the pipeline reports a ball in flight (ballistic-fit window). Before
    that the ball is not visible, unless it was reported before the throw (``show_parked_ball_prob``)."""

    obs_delay_steps_range: tuple[int, int] = (1, 5)
    """Latency (control steps of 20 ms) of the ball observation, sampled per throw (VICON + MQTT + filter;
    not measured yet, so up to 100 ms: 80-120 ms cost the 2026-10-27 baseline, trained on 1-3 steps, 6 points of
    catch rate). The default sizes the perception buffer and must hold the largest delay. If the deploy filter
    predicts the latency away, set this to the residual latency."""

    obs_pos_noise_std: float = 0.005
    """Std (m) of the position noise per axis (VICON throws: 4–5 mm around a drag-fitted parabola)."""

    obs_vel_noise_std: float = 0.1
    """Std (m/s) of the velocity noise per axis (estimated by the deploy filter; assumption)."""

    obs_pos_bias: float = 0.01
    """Half range (m) of a per-throw constant position offset per axis (marker centroid, calibration)."""

    obs_dropout_prob: float = 0.05
    """Probability per control step that a dropout burst starts (VICON throws: 0.047)."""

    obs_dropout_max_steps: int = 3
    """Burst length is uniform in 1..N control steps (VICON throws: 11×1, 7×2, 2×3; 6.8 % of the steps)."""

    hide_in_catch_zone_prob: float = 0.5
    """Probability per throw that the arms occlude the ball for its whole stay in the catch box (VICON throws:
    about a third lost the ball at the catch, the rest tracked it for another 0.25–1.2 s)."""

    max_coast_steps: int = 3
    """Missing measurements bridged by ballistic prediction (the tracker gives up after 8 frames ≈ 67 ms);
    after that the ball counts as not visible."""

    hide_lost_ball_below: float | None = None
    """Once the launched ball is lower than this (m above the ground), it counts as lost for the rest of the throw and
    the tracker no longer reports it (``ball_lost``): the robot sees no ball, as while it waits, instead of a ball on
    the floor it never saw in training. The live pipeline must apply the same rule. None: off."""

    hide_lost_ball_beyond: float | None = None
    """The same once the ball is farther than this (m, horizontal) from the robot root after its planned arrival time
    (flown past). None: off."""

    show_parked_ball_prob: float = 0.0
    """Share of the throws whose ball is reported already while it waits at the release point, as VICON sees it in the
    thrower's hand, swaying slowly (``parked_ball_sway``). The live pipeline should forward a ball only in ballistic
    flight, but the policy must not react to a ball before the throw either way (Advanced-S: 0.5). 0: the ball is
    reported from the launch on."""

    parked_ball_sway: float = 0.08
    """Amplitude (m) of the sway of a reported parked ball per axis, uniform up to this per throw."""

    parked_ball_sway_freq_range: tuple[float, float] = (0.2, 1.0)
    """Frequency (Hz) of that sway; 0.08 m at 1 Hz moves the ball at up to 0.5 m/s."""

    hide_lost_ball_prob: float = 1.0
    """Share of the throws whose lost ball is hidden by ``hide_lost_ball_below`` / ``_beyond``; in the others it stays
    visible on the floor (lying, rolling, bouncing), as VICON reports it when the pipeline does not hide it. VICON
    Shogun tracks the ball wherever it is, so the policy must cope with both (Advanced-S: 0.5)."""

    gate_max_deviation: float | None = None
    """Catchability gate (a rule for the live pipeline, evaluated in simulation): decided once per throw, at its first
    measurement that reaches the robot. The ball's path is predicted from that measurement (gravity and drag with
    ``gate_drag_coefficient``); if it comes no closer than this (m, horizontal) to ``gate_center`` while it is within
    ``gate_height_range``, the throw counts as uncatchable (``ball_gated``) and is never reported, so the robot keeps
    standing as while it waits. The height matters: a ball from the side can cross right in front of the robot at head
    height and come down beyond reach, and its line of flight alone would pass. None: off."""

    gate_center: tuple[float, float] = (0.3, 0.0)
    """Catch point of the gate (m, root yaw frame: forward, left), the middle of the trained aim points."""

    gate_height_range: tuple[float, float] = (-0.05, 0.6)
    """Catchable heights of the gate (m above the root): with the pelvis at 0.78 m about 0.75-1.4 m above the ground,
    the trained aim heights of Advanced-E."""

    gate_drag_coefficient: float = 0.375
    """Drag coefficient the gate's prediction assumes (the middle of ``drag_coefficient_range``), with the mean ball
    mass: the live pipeline knows the ball, not each throw's randomized drag and mass."""

    # ── observation contract 2 (K1 of the Unified-7 plan, spec Section 6.1). All off by default: the tasks of the
    #    first contract and their random streams stay as they were ──
    flight_flag: bool = False
    """Model the pipeline's judgement whether the reported ball is in free flight right now (``ball_in_flight``, see
    ``BallCommand._update_flight_flag``), and with it ``airborne`` and :meth:`BallCommand.intercepts`. The actor terms
    of contract 2 need it. The first contract predicts an interception for every reported ball: one in the thrower's
    hand looks like a ball arriving in 0.2 s a few metres away, one on the floor like a ball arriving here and now,
    and Advanced-E ran toward both and fell (pitfalls 39, 40)."""

    flight_end_delay_range: tuple[float, float] = (0.02, 0.06)
    """``flight_flag``: time (s) in contact after which the pipeline no longer takes the ball for flying, per throw
    (its ballistic test fails after a few samples; assumed, not measured). A bounce touches the floor for one control
    step and keeps the flag."""

    flight_flag_error_prob: float = 0.0
    """``flight_flag``: share of the throws whose flag is wrong throughout: in half of them every reported ball counts
    as flying, in the other half none does. So the policy cannot rely on the flag alone."""

    obs_vel_fd_dt: float | None = None
    """Form the reported velocity as the difference of two position measurements this far apart (s), as Phillip's
    bridge does with consecutive VICON samples (1/120 s): its noise is sqrt(2) · ``obs_pos_noise_std`` / dt per axis
    (0.85 m/s for 5 mm at 120 Hz, against the 0.1 m/s of ``obs_vel_noise_std``) and goes with the noise of the reported
    position. None: independent noise of ``obs_vel_noise_std``."""

    coast_only_in_flight: bool = False
    """With ``flight_flag``: while a measurement is missing, an estimate that is not flagged as flying and was last
    reported slower than ``coast_hold_max_speed`` keeps its last position and velocity for ``max_coast_steps``;
    every other estimate is bridged by the ballistic prediction. False (the first contract): every estimate is
    coasted with gravity, so a ball held in the thrower's hand or resting in the arms seems to drop out of them for
    up to three steps at every dropout."""

    coast_hold_max_speed: float = 3.0
    """``coast_only_in_flight``: an unflagged estimate is held only below this reported speed (m/s). A resting ball's
    velocity noise (0.85 m/s per axis) exceeds it in under 1 % of the samples; a ball that was released and is not
    flagged yet (2-5 control steps), or one whose flag is wrong for the whole throw, flies at 4-9 m/s, and holding
    it would leave the estimate 0.2-0.4 m behind."""

    hide_after_catch_zone: bool = False
    """A throw hidden in the catch box (``hide_in_catch_zone_prob``) stays hidden for the rest of the throw once the
    launched ball was inside, also after it left the box again, as Phillip's deploy term hides it. False: hidden only
    while it is inside."""
