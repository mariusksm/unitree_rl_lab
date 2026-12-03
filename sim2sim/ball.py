"""The ball as the actor perceives it, in numpy: port of the VICON model of ``BallCommand`` (Isaac).

Same logic as ``BallCommand._update_perception`` and ``observations.ball_perceived_*`` for one robot: every control
step the tracker measures the ball relative to the root in the yaw frame (position relative to the root, world
velocity rotated); the measurement is valid once the ball has flown for the detection delay, unless a dropout burst
or the occlusion in the catch box hides it; it reaches the robot ``obs_delay`` steps late with a per-throw bias and
noise; missing measurements are bridged ballistically for ``max_coast_steps``, then the ball is lost. The parameters
are those of ``commands.ball_throw`` in the run's ``params/env.yaml`` (the final values of the perception
curriculum). ``tools/check_ball_obs.py`` checks this port against observations recorded in Isaac.
"""

from __future__ import annotations

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
NOT_SEEN = 1_000_000  # steps since the last measurement before the first one of a throw


def yaw_of(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def to_yaw_frame(vec: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate a world vector into the frame turned by ``yaw`` about z (Isaac: quat_apply_inverse(yaw_quat(q), v))."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1], vec[2]])


def ballistic_intercept(pos_b: np.ndarray, vel_b: np.ndarray, catch_height: float, max_time: float):
    """Descending crossing of a drag-free trajectory with the plane ``catch_height`` above the root.

    Same as ``observations._ballistic_intercept``: [x, y, time to go], time 0 if the plane is never reached.
    """
    disc = vel_b[2] ** 2 + 2.0 * 9.81 * (pos_b[2] - catch_height)
    t_go = np.clip((vel_b[2] + np.sqrt(max(disc, 0.0))) / 9.81, 0.0, max_time) if disc > 0.0 else 0.0
    return np.array([pos_b[0] + vel_b[0] * t_go, pos_b[1] + vel_b[1] * t_go, t_go])


def drag_intercept(pos_b: np.ndarray, vel_b: np.ndarray, drag_per_mass: float, catch_height: float, max_time: float,
                   nodes: int = 24, passes: int = 3, iterations: int = 2, tolerance: float = 0.05) -> np.ndarray:
    """Where and when the ball comes down through the plane ``catch_height`` above the root under gravity and
    quadratic air drag: [x, y, time to go], zeros if it does not. Same as ``ball_command.drag_intercept`` (observation
    contract 2): Newton steps on the crossing time from the drag-free one, the drag as the trapezoid integral of
    (t - s) a(s) over ``nodes`` intervals with the velocity refined by ``passes`` Picard passes."""
    pos_b, vel_b = np.asarray(pos_b, dtype=float), np.asarray(vel_b, dtype=float)
    disc = vel_b[2] ** 2 + 2.0 * 9.81 * (pos_b[2] - catch_height)
    t = float(np.clip((vel_b[2] + np.sqrt(max(disc, 0.0))) / 9.81, 0.0, max_time))
    fractions = np.linspace(0.0, 1.0, nodes + 1)

    def flight(time: float) -> tuple[np.ndarray, np.ndarray]:
        times = time * fractions
        half_dt = 0.5 * time / nodes
        vel_free = vel_b + GRAVITY * times[:, None]
        vel = vel_free
        for _ in range(passes):
            acc = -drag_per_mass * np.linalg.norm(vel, axis=1, keepdims=True) * vel
            dv = np.cumsum((acc[1:] + acc[:-1]) * half_dt, axis=0)
            vel = vel_free + np.vstack([np.zeros(3), dv])
        acc = -drag_per_mass * np.linalg.norm(vel, axis=1, keepdims=True) * vel
        integrand = (time - times)[:, None] * acc
        return ((integrand[1:] + integrand[:-1]) * half_dt).sum(axis=0), vel[-1]

    for _ in range(iterations):
        drag, vel_end = flight(t)
        height = pos_b[2] + vel_b[2] * t - 0.5 * 9.81 * t * t + drag[2]
        t = float(np.clip(t + (height - catch_height) / max(-vel_end[2], 0.5), 0.0, max_time))
    drag, _ = flight(t)
    height = pos_b[2] + vel_b[2] * t - 0.5 * 9.81 * t * t + drag[2]
    ahead = pos_b[2] >= catch_height or vel_b[2] > 0.0  # a ball below the plane that falls has passed it
    if not (disc > 0.0 and ahead and (abs(height - catch_height) <= tolerance or t >= max_time - 1e-6)):
        return np.zeros(3)
    return np.array([pos_b[0] + vel_b[0] * t + drag[0], pos_b[1] + vel_b[1] * t + drag[1], t])


def closest_catchable_approach(pos_b: np.ndarray, vel_b: np.ndarray, center, height_range, drag_per_mass: float,
                                step: float = 0.01, horizon: float = 2.0) -> float:
    """How close (m, horizontal) the ball comes to ``center`` while within ``height_range`` (m above the root),
    predicted under gravity and drag as ``ball_command.closest_catchable_approach``; inf if never."""
    pos, vel = np.array(pos_b, dtype=float), np.array(vel_b, dtype=float)
    center, closest = np.asarray(center, dtype=float), np.inf
    for _ in range(int(round(horizon / step))):
        new_vel = vel + (GRAVITY - drag_per_mass * np.linalg.norm(vel) * vel) * step
        pos = pos + 0.5 * (vel + new_vel) * step
        vel = new_vel
        if height_range[0] <= pos[2] <= height_range[1]:
            closest = min(closest, float(np.linalg.norm(pos[:2] - center)))
    return closest


class Perception:
    """Perceived ball of one robot; ``reset()`` at every new throw, ``update()`` every control step.

    With ``flight_flag`` in ``cfg`` (observation contract 2) it also models the pipeline's judgement whether the ball
    is in free flight and returns the actor terms of that contract; ``intercept`` then holds the parameters of the
    actor's ``ball_intercept`` term (``catch_height``, ``max_time``, ``drag_per_mass``; ``params`` in the run's
    ``deploy.yaml``)."""

    def __init__(self, cfg: dict, step_dt: float, rng: np.random.Generator, catch_height: float = 0.15,
                 intercept: dict | None = None):
        self.cfg, self.step_dt, self.rng, self.catch_height = cfg, step_dt, rng, catch_height
        self.contract_2 = bool(cfg.get("flight_flag"))
        self.intercept = intercept or {}
        if self.contract_2 and "drag_per_mass" not in self.intercept:
            raise ValueError("observation contract 2 needs the parameters of the ball_intercept term (drag_per_mass)")
        # the thrower's wind-up before a reported throw (BallCommandCfg.windup_paths)
        paths = cfg.get("windup_paths")
        self.windup = np.array([p["path"] for p in paths], dtype=float) if paths else None
        self.windup_speed = np.array([p["release_speed"] for p in paths], dtype=float) if paths else None
        self.zone_lo = np.array([cfg["catch_zone_x"][0], cfg["catch_zone_y"][0], cfg["catch_zone_z"][0]])
        self.zone_hi = np.array([cfg["catch_zone_x"][1], cfg["catch_zone_y"][1], cfg["catch_zone_z"][1]])
        n = int(cfg["obs_delay_steps_range"][1]) + 1  # ring buffer sized for the largest delay
        self.meas_pos, self.meas_vel, self.meas_valid = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, dtype=bool)
        self.meas_flying = np.zeros(n, dtype=bool)  # measurement of the flying ball (only these count for the gate)
        self.index = 0
        self.last_pos, self.last_vel = np.zeros(3), np.zeros(3)
        self.reset()

    def reset(self, throw=None, windup=None):
        """New throw: forget the old one and sample this throw's tracker imperfections. With wind-up paths
        (``windup_paths``) either ``throw`` (release point ``release``, aim point ``target``, ``flight_time``) gives
        the direction and speed the drawn path is fitted to, or ``windup`` gives (path index, scale, horizontal
        direction) as Isaac drew them (replay of a recording)."""
        cfg = self.cfg
        self.meas_valid[:] = False
        self.meas_flying[:] = False
        self.steps_since_measurement = NOT_SEEN
        self.dropout_left = 0
        self.pos_b, self.vel_b, self.visible = np.zeros(3), np.zeros(3), False
        self.lost = False  # hide_lost_ball_below / _beyond: no longer reported for this throw
        self.gated, self.gate_decided = False, False  # gate_max_deviation: judged uncatchable, never reported
        lo, hi = cfg["obs_delay_steps_range"]
        self.delay = min(int(self.rng.integers(lo, hi + 1)), len(self.meas_valid) - 1)
        self.detection_delay = float(self.rng.uniform(*cfg["detection_delay_range"]))
        self.bias = self.rng.uniform(-cfg["obs_pos_bias"], cfg["obs_pos_bias"], 3)
        self.hide_in_zone = bool(self.rng.random() < cfg["hide_in_catch_zone_prob"])
        # shares per throw (no random draw at 0 or 1, so older runs repeat exactly): the lost ball hidden
        # (hide_lost_ball_prob), the ball reported already in the thrower's hand, swaying (show_parked_ball_prob)
        self.hide_lost = self._flag(cfg.get("hide_lost_ball_prob", 1.0))
        self.show_parked = self._flag(cfg.get("show_parked_ball_prob", 0.0))
        self.sway_t = 0.0
        if self.show_parked:
            self.sway_amp = self.rng.uniform(0.0, cfg.get("parked_ball_sway", 0.08), 3)
            self.sway_omega = 2.0 * np.pi * float(self.rng.uniform(*cfg.get("parked_ball_sway_freq_range", (0.2, 1.0))))
            self.sway_phase = self.rng.uniform(0.0, 2.0 * np.pi, 3)
        self.windup_index, self.windup_scale, self.windup_dir = 0, 1.0, np.array([1.0, 0.0])
        if self.show_parked and self.windup is not None:
            if windup is not None:
                self.windup_index, self.windup_scale = int(windup[0]), float(windup[1])
                self.windup_dir = np.asarray(windup[2], dtype=float)
            elif throw is not None:
                self.windup_index = int(self.rng.integers(0, len(self.windup)))
                delta, time = np.asarray(throw.target) - np.asarray(throw.release), throw.flight_time
                speed = np.linalg.norm((delta - 0.5 * GRAVITY * time**2) / time)
                self.windup_scale = float(np.clip(speed / self.windup_speed[self.windup_index], 0.6, 1.5))
                self.windup_dir = delta[:2] / max(float(np.linalg.norm(delta[:2])), 1e-6)
        self.zone_latch = False  # hide_after_catch_zone: the launched ball was in the catch box during this throw
        # observation contract 2 (flight_flag): the pipeline's judgement whether the ball is in free flight
        self.airborne, self.in_flight = False, False
        self.airborne_time = self.contact_time = 0.0
        self.ballistic, self.flag_now = False, False
        self.meas_ballistic = np.zeros(len(self.meas_valid), dtype=bool)
        self.flag_mode = 0  # 1: every reported ball counts as flying, 2: none does (flight_flag_error_prob)
        if self.contract_2:
            self.flight_end_delay = float(self.rng.uniform(*cfg.get("flight_end_delay_range", (0.02, 0.06))))
            error_prob = cfg.get("flight_flag_error_prob", 0.0)
            if error_prob > 0.0:
                draw = self.rng.random()
                self.flag_mode = 1 if draw < 0.5 * error_prob else 2 if draw < error_prob else 0

    def _flag(self, prob: float) -> bool:
        return True if prob >= 1.0 else False if prob <= 0.0 else bool(self.rng.random() < prob)

    def in_zone(self, ball_pos_w, root_pos_w, root_quat_w) -> bool:
        """Ball inside the catch box (root yaw frame), as ``BallCommand._update_catch_state``."""
        ball_b = to_yaw_frame(np.asarray(ball_pos_w) - root_pos_w, yaw_of(root_quat_w))
        return bool(np.all((ball_b >= self.zone_lo) & (ball_b <= self.zone_hi)))

    def update(self, launched: bool, time_since_throw: float, ball_pos_w, ball_vel_w, root_pos_w, root_quat_w,
               in_zone: bool | None = None, flight_time: float | None = None, touching: bool = False,
               time_to_launch: float = 0.0, contact_run_s: float | None = None, contact_whole: bool = False):
        """``touching``: the ball was in contact with anything (robot, floor) during this control step; needed with
        ``flight_flag`` (observation contract 2). ``contact_run_s``: how long the contact that is still on at the end of
        the control step has lasted within it (s, counted in physics steps), ``contact_whole``: it covered the whole
        control step; without them a touching control step counts as a whole step of contact. ``time_to_launch``:
        seconds until the launch (0 once launched), for the wind-up of a ball reported before the throw."""
        cfg = self.cfg
        yaw = yaw_of(root_quat_w)
        pos_b = to_yaw_frame(np.asarray(ball_pos_w) - root_pos_w, yaw)
        vel_b = to_yaw_frame(np.asarray(ball_vel_w), yaw)
        if in_zone is None:
            in_zone = self.in_zone(ball_pos_w, root_pos_w, root_quat_w)

        # a lost ball is no longer reported (BallCommandCfg.hide_lost_ball_below / _beyond; ground at z = 0)
        below, beyond = cfg.get("hide_lost_ball_below"), cfg.get("hide_lost_ball_beyond")
        if launched and self.hide_lost and below is not None and ball_pos_w[2] < below:
            self.lost = True
        past = flight_time is not None and time_since_throw > flight_time
        if launched and self.hide_lost and beyond is not None and past:
            self.lost |= bool(np.linalg.norm(pos_b[:2]) > beyond)

        # what the tracker measures now; dropouts come in bursts of 1..obs_dropout_max_steps steps
        flying = launched and time_since_throw >= self.detection_delay and not self.lost
        detected = flying
        if self.show_parked and not launched:  # the ball before the throw, held and swaying (show_parked_ball_prob)
            self.sway_t += self.step_dt
            angle = self.sway_omega * self.sway_t + self.sway_phase
            offset, offset_vel = self.sway_amp * np.sin(angle), self.sway_amp * self.sway_omega * np.cos(angle)
            if self.windup is not None:
                windup, windup_vel = self._windup_offset(time_to_launch, yaw)
                offset, offset_vel = offset + windup, offset_vel + windup_vel
            pos_b = pos_b + offset
            vel_b = vel_b + offset_vel
            detected = True
        if cfg.get("report_through_release") and self.show_parked and launched and not self.lost:
            detected = True  # a ball tracked in the hand stays tracked through the release
        burst_start = self.dropout_left == 0 and self.rng.random() < cfg["obs_dropout_prob"]
        burst_length = int(self.rng.integers(1, cfg["obs_dropout_max_steps"] + 1))
        if burst_start:
            self.dropout_left = burst_length
        if cfg.get("hide_after_catch_zone"):  # once in the box, hidden for the rest of the throw (if lost balls are)
            self.zone_latch = self.zone_latch or (in_zone and launched)
            in_zone = in_zone or (self.zone_latch and self.hide_lost)
        occluded = self.dropout_left > 0 or (self.hide_in_zone and in_zone)
        self.dropout_left = max(self.dropout_left - 1, 0)
        self.index = (self.index + 1) % len(self.meas_valid)
        self.meas_pos[self.index], self.meas_vel[self.index] = pos_b, vel_b
        self.meas_valid[self.index] = detected and not occluded
        self.meas_flying[self.index] = flying
        if self.contract_2:
            if contact_run_s is None:
                contact_run_s, contact_whole = (self.step_dt if touching else 0.0), bool(touching)
            self.meas_ballistic[self.index] = self._flight_flag(launched, touching, detected, contact_run_s, contact_whole)

        # what reaches the robot: the measurement of ``delay`` steps ago, noisy and biased
        read = (self.index - self.delay) % len(self.meas_valid)
        valid = bool(self.meas_valid[read])
        pos_noise = self.rng.normal(0.0, 1.0, 3) * cfg["obs_pos_noise_std"]
        meas_pos = self.meas_pos[read] + self.bias + pos_noise
        if cfg.get("obs_vel_fd_dt") is None:
            meas_vel = self.meas_vel[read] + self.rng.normal(0.0, 1.0, 3) * cfg["obs_vel_noise_std"]
        else:  # the difference of two position measurements obs_vel_fd_dt apart, each with the position noise
            previous = self.rng.normal(0.0, 1.0, 3) * cfg["obs_pos_noise_std"]
            meas_vel = self.meas_vel[read] + (pos_noise - previous) / cfg["obs_vel_fd_dt"]

        # catchability gate (BallCommandCfg.gate_max_deviation): decided once, on the first measurement of the flying
        # ball that arrives; gate_drag_per_mass is set by run.py from the nominal drag coefficient, air density and ball
        if cfg.get("gate_max_deviation") is not None:
            if valid and self.meas_flying[read] and not self.gate_decided:
                self.gate_decided = True
                center = cfg.get("gate_center") or (0.3, 0.0)
                heights = cfg.get("gate_height_range") or (-0.05, 0.6)
                gate_vel = meas_vel
                if cfg.get("obs_vel_fd_dt") is not None:  # the gate fits the detection window (BallCommand)
                    gate_vel = self.meas_vel[read] + self.rng.normal(0.0, 1.0, 3) * cfg["obs_vel_noise_std"]
                miss = closest_catchable_approach(meas_pos, gate_vel, center, heights, cfg["gate_drag_per_mass"])
                self.gated = miss > cfg["gate_max_deviation"]
            valid = valid and not self.gated

        # missing measurement: coast on the last estimate with the ballistic model
        self.steps_since_measurement = 0 if valid else self.steps_since_measurement + 1
        coast_t = self.steps_since_measurement * self.step_dt
        coast_pos = self.last_pos + self.last_vel * coast_t + 0.5 * GRAVITY * coast_t**2
        coast_vel = self.last_vel + GRAVITY * coast_t
        slow = float(np.linalg.norm(self.last_vel)) < cfg.get("coast_hold_max_speed", 3.0)
        if cfg.get("coast_only_in_flight") and not self.flag_now and slow:
            coast_pos, coast_vel = self.last_pos, self.last_vel  # slow and not flagged as flying: the last value stands
        if valid:
            self.last_pos, self.last_vel = meas_pos, meas_vel

        self.visible = self.steps_since_measurement <= cfg["max_coast_steps"]
        self.pos_b = (meas_pos if valid else coast_pos) * self.visible
        self.vel_b = (meas_vel if valid else coast_vel) * self.visible
        if self.contract_2:  # the flag travels with its measurement; a coasted estimate keeps the last one
            if valid:
                self.flag_now = bool(self.meas_ballistic[read])
            self.in_flight = self.flag_now and self.visible

    def _windup_offset(self, time_to_launch: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the thrower's hand holds the ball relative to the release point and how fast it moves, in the root's
        yaw frame (``BallCommand._windup_offset``): the throw's wind-up path at the control steps left until the
        launch."""
        path = self.windup[self.windup_index] * self.windup_scale
        last = len(path) - 1
        # control steps until the launch step (the tolerance keeps float noise at whole steps from adding one)
        steps_left = int(np.ceil(time_to_launch / self.step_dt - 1e-4))
        frame = int(np.clip(last - steps_left, 0, last))
        point, before = path[frame], path[max(frame - 1, 0)]
        velocity = (point - before) / self.step_dt
        along = self.windup_dir
        left = np.array([-along[1], along[0]])

        def to_frame(local: np.ndarray) -> np.ndarray:
            world = np.array([*(local[0] * along + local[1] * left), local[2]])
            return to_yaw_frame(world, yaw)

        return to_frame(point), to_frame(velocity)

    def _flight_flag(self, launched: bool, touching: bool, detected: bool, contact_run_s: float,
                     contact_whole: bool) -> bool:
        """What the pipeline says about this step's measurement (``BallCommand._update_flight_flag``): in free flight
        once the launched ball has touched nothing for the detection delay, no longer once it has been in contact
        without a break for the end delay (counted in physics steps: a bounce is shorter); wrong for the whole throw
        in the share ``flight_flag_error_prob``."""
        self.airborne = launched and not touching
        self.airborne_time = self.airborne_time + self.step_dt if self.airborne else 0.0
        contact = self.contact_time + contact_run_s if contact_whole else contact_run_s
        self.contact_time = contact if launched else 0.0
        # (Isaac sums the step in float32: a delay that is an exact multiple of the step can fall on the other side)
        begins = self.airborne_time >= self.detection_delay
        ends = self.contact_time >= self.flight_end_delay or not launched
        self.ballistic = (self.ballistic or begins) and not ends
        flag = detected if self.flag_mode == 1 else self.ballistic
        return bool(flag and self.flag_mode != 2)

    def actor_terms(self) -> dict[str, np.ndarray]:
        """The ball terms of the actor observation (zeros while not visible): ``ball_state``, ``ball_visible`` and
        ``ball_intercept``; with observation contract 2 the intercept with drag and only for a ball flagged as flying,
        plus ``ball_in_flight`` and ``ball_meas_age``."""
        terms = {
            "ball_state": np.concatenate([self.pos_b, self.vel_b]),
            "ball_visible": np.array([float(self.visible)]),
        }
        if not self.contract_2:
            terms["ball_intercept"] = ballistic_intercept(self.pos_b, self.vel_b, self.catch_height, 3.0) * float(
                self.visible
            )
            return terms
        p = self.intercept
        intercept = drag_intercept(
            self.pos_b, self.vel_b, p["drag_per_mass"], p.get("catch_height", self.catch_height), p.get("max_time", 3.0)
        )
        limit = max(int(self.cfg["max_coast_steps"]), 1)
        age = min(self.steps_since_measurement, limit) / limit
        terms["ball_intercept"] = intercept * float(self.in_flight)
        terms["ball_in_flight"] = np.array([float(self.in_flight)])
        terms["ball_meas_age"] = np.array([age * float(self.visible)])
        return terms


# ── throws (port of BallCommand._sample_throw, _solve_launch_velocity, _drag_displacement) ─────────────────────────


def flight_time_from_apex(release_z: float, target_z: float, apex_z: float) -> float:
    return float(np.sqrt(2.0 * (apex_z - release_z) / 9.81) + np.sqrt(2.0 * (apex_z - target_z) / 9.81))


def drag_displacement(throw_vel: np.ndarray, flight_time: float, drag_per_mass: float, nodes: int) -> np.ndarray:
    """Displacement after ``flight_time`` caused by the drag acceleration -(k/m)|v|v.

    Trapezoid rule on ``nodes`` intervals, velocity refined by two Picard passes, as in Isaac.
    """
    times = flight_time * np.linspace(0.0, 1.0, nodes + 1)
    dt = flight_time / nodes
    vel_free = throw_vel + GRAVITY * times[:, None]
    vel = vel_free
    for _ in range(2):
        acc = -drag_per_mass * np.linalg.norm(vel, axis=1, keepdims=True) * vel
        dv = np.cumsum(0.5 * (acc[1:] + acc[:-1]) * dt, axis=0)
        vel = vel_free + np.vstack([np.zeros(3), dv])
    acc = -drag_per_mass * np.linalg.norm(vel, axis=1, keepdims=True) * vel
    integrand = (flight_time - times)[:, None] * acc
    return (0.5 * (integrand[1:] + integrand[:-1]) * dt).sum(axis=0)


class Throw:
    """One throw of ``BallCommand``, sampled in the robot's heading frame at the reset and frozen."""

    def __init__(self, cfg: dict, root_pos: np.ndarray, root_yaw: float, ball_area: float, rng: np.random.Generator,
                 wait: tuple[float, float], log_wait: bool):
        u = lambda r: float(rng.uniform(*r))  # noqa: E731
        c, s = np.cos(root_yaw), np.sin(root_yaw)
        heading = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        distance, azimuth = u(cfg["throw_distance_range"]), u(cfg["throw_direction_range"])
        self.release = root_pos + heading @ np.array([distance * np.cos(azimuth), distance * np.sin(azimuth), 0.0])
        self.release[2] = u(cfg["release_height_range"])
        aim = np.array([u(cfg["target_forward_range"]), u(cfg["target_lateral_range"]), 0.0])
        self.aim = aim
        self.target = root_pos + heading @ aim
        self.target[2] = u(cfg["target_height_range"])
        apex = max(u(cfg["apex_height_range"]), max(self.release[2], self.target[2]) + 0.05)
        self.flight_time = flight_time_from_apex(self.release[2], self.target[2], apex)
        self.drag_coeff = 0.5 * cfg["air_density"] * u(cfg["drag_coefficient_range"]) * ball_area  # F = -k |v| v
        self.delay = wait[0] * (wait[1] / wait[0]) ** rng.random() if log_wait else u(wait)
        self.velocity_noise = rng.normal(0.0, 1.0, 3) * cfg["velocity_noise"]
        self.iterations, self.nodes = int(cfg["drag_solver_iterations"]), int(cfg["drag_solver_nodes"])

    def aim_at(self, root_pos: np.ndarray, root_yaw: float):
        """``aim_at_launch``: move the aim point to the robot as it stands at the launch (same offsets in its heading
        frame, same height); the release point stays."""
        c, s = np.cos(root_yaw), np.sin(root_yaw)
        height = self.target[2]
        self.target = root_pos + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self.aim
        self.target[2] = height

    def launch_velocity(self, ball_mass: float) -> np.ndarray:
        """Velocity that reaches the target after the flight time with gravity and drag, plus the velocity noise."""
        t, c = self.flight_time, self.drag_coeff / ball_mass
        ballistic = self.target - self.release - 0.5 * GRAVITY * t**2
        vel = ballistic / t
        for _ in range(self.iterations):
            vel = (ballistic - drag_displacement(vel, t, c, self.nodes)) / t
        return vel + self.velocity_noise


# ── catch check (port of BallCommand._update_catch_state and the ball terminations) ────────────────────────────────


def palm_geometry(ball_pos, hand_pos, hand_rot, cfg: dict) -> tuple[np.ndarray, float]:
    """Per hand whether the ball centre lies on its palm side, and its height above the mean palm height
    (``BallCommand._palm_geometry``; palm points and normals of ``cfg`` in the hand body frames)."""
    points, normals = np.asarray(cfg["palm_points"], dtype=float), np.asarray(cfg["palm_normals"], dtype=float)
    palm = np.asarray(hand_pos) + np.einsum("hij,hj->hi", hand_rot, points)
    normal = np.einsum("hij,hj->hi", hand_rot, normals)
    to_ball = np.asarray(ball_pos) - palm
    distance = np.linalg.norm(to_ball, axis=1)
    alignment = np.sum(normal * to_ball, axis=1) / np.maximum(distance, 1e-6)
    on_palm = (alignment >= cfg["min_palm_alignment"]) & (distance <= cfg["max_palm_distance"])
    return on_palm, float(ball_pos[2] - palm[:, 2].mean())


class CatchState:
    """Secured steps, confirmation and hold phase of one throw, as ``BallCommand`` tracks them."""

    def __init__(self, cfg: dict, step_dt: float):
        self.cfg, self.step_dt = cfg, step_dt
        self.zone_lo = np.array([cfg["catch_zone_x"][0], cfg["catch_zone_y"][0], cfg["catch_zone_z"][0]])
        self.zone_hi = np.array([cfg["catch_zone_x"][1], cfg["catch_zone_y"][1], cfg["catch_zone_z"][1]])
        self.reset()

    def reset(self):
        self.secured_steps, self.steps_since_confirm, self.confirmed = 0, 0, False
        self.steps_since_contact = np.full(2, NOT_SEEN)
        self.in_zone = False
        self.hold_distance, self.forbidden = 0.0, False

    @property
    def catch_complete(self) -> bool:
        held = self.steps_since_confirm * self.step_dt >= self.cfg["hold_after_catch_s"] - 1e-6
        return self.confirmed and held

    def update(
        self, in_flight: bool, ball_pos, ball_vel, root_pos, root_quat, root_lin_vel, arm_force, torso_force,
        hand_force=None, hand_pos=None, hand_rot=None, support_force: float = 0.0, forbidden_force: float = 0.0,
    ):
        """``arm_force``: strongest ball force per arm (any arm link); ``hand_force``, ``hand_pos``, ``hand_rot``:
        ball force, position and rotation matrix of the [left, right] hand body, needed with ``palm_hold``;
        ``support_force`` / ``forbidden_force``: strongest ball force on an arm link other than the hands / on a
        forbidden body (``forbidden_body_names``), needed with ``contact_map`` (since 2026-11-01)."""
        cfg = self.cfg
        ball_b = to_yaw_frame(np.asarray(ball_pos) - root_pos, yaw_of(root_quat))
        self.in_zone = bool(np.all((ball_b >= self.zone_lo) & (ball_b <= self.zone_hi)))  # also the occlusion zone
        # hold definition of 2026-11-01: within hold_radius of the (fixed) hold point instead of the catch box
        hold_zone = self.in_zone
        if cfg.get("hold_radius") is not None:
            self.hold_distance = float(np.linalg.norm(ball_b - np.asarray(cfg["hold_point"], dtype=float)))
            hold_zone = self.hold_distance <= cfg["hold_radius"]
        palm_hold = bool(cfg.get("palm_hold", False))  # runs before 2026-10-29 have no such key
        if palm_hold:
            on_palm, above_palms = palm_geometry(ball_pos, hand_pos, hand_rot, cfg)
            contact = (np.asarray(hand_force) > cfg["contact_force_threshold"]) & on_palm
        else:
            contact = np.asarray(arm_force) > cfg["contact_force_threshold"]
        self.steps_since_contact = np.where(contact, 0, self.steps_since_contact + 1)
        recent = self.steps_since_contact <= cfg["contact_grace_steps"]
        if palm_hold:
            touching = bool(recent.all()) and above_palms >= cfg["min_ball_above_palms"]
        else:
            touching = recent.all() if cfg["require_both_arms"] else recent.any()
        secured = (
            in_flight
            and hold_zone
            and np.linalg.norm(np.asarray(ball_vel) - root_lin_vel) < cfg["secure_rel_vel"]
            and ball_pos[2] > cfg["secure_min_height"]
            and touching
        )
        if cfg.get("contact_map"):
            # catching (until the confirmation): only the palms, the torso up to max_torso_force_catching; holding:
            # forearm, wrist, back of a hand and belly may support; upper arms and a torso above the limit never
            threshold = cfg["contact_force_threshold"]
            arm_support = bool(np.any((np.asarray(hand_force) > threshold) & ~on_palm)) or support_force > threshold
            self.forbidden = torso_force > cfg["max_torso_force_holding"] or forbidden_force > threshold
            catching_ok = not arm_support and torso_force <= cfg["max_torso_force_catching"]
            secured = secured and not self.forbidden and (self.confirmed or catching_ok)
        elif cfg.get("max_torso_force") is not None:
            secured = secured and torso_force <= cfg["max_torso_force"]
        self.secured_steps = self.secured_steps + 1 if secured else 0
        confirmed_now = not self.confirmed and self.secured_steps >= cfg["secure_steps"]
        self.steps_since_confirm += int(self.confirmed)
        self.confirmed = self.confirmed or confirmed_now
