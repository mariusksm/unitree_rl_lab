"""Check the ball that is not in play of a Unified task in Isaac (K3 of the Unified-7 plan): the throws beyond reach,
the standing reference, the wind-up of a reported ball and the floor a lost ball bounces on.

No policy is needed: the robot is pinned to its reference. After every control step its state is overwritten with the
reference's pose, and its joint targets are the reference's joint angles, so it stands where the reference stands (in a
cycle with a throw beyond reach: in the waiting pose). Every throw is aimed beyond reach (``--share``), its ball is
reported before the launch without sway, and the perception has no dropouts.

    python scripts/rsl_rl/check_out_of_play.py --headless --num_envs 64 --steps 2000 --out out_of_play.json

Reported per kind of throw (to the side, short, over the head): where the ball is at the planned arrival seen from the
root, its closest approach to a shoulder joint in flight, where it first meets the floor; that none is confirmed and how
the episodes end; that the reference's frame stands in such a cycle; the reported ball around the release (no gap, step
lengths); the rebound from the floor against the ball's restitution; the restitution of the robot's shapes.
"""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="Unitree-G1-29dof-BallCatch-Unified7")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--share", type=float, default=1.0, help="Share of the throws aimed beyond reach.")
parser.add_argument("--keep_curriculum", action="store_true",
                    help="Keep the task's curriculum terms (its easy throws) and print what they log at the end: the "
                         "pinned robot catches nothing, so every throw in play is a counted failure.")
parser.add_argument("--out", type=str, required=True, help="Result file (.json).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

SHOULDERS = ["left_shoulder_pitch_link", "right_shoulder_pitch_link"]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
GRAVITY = 9.81
REACH = 0.6  # m from a shoulder joint: the palm centre gets about 0.5 m far, the ball's radius is 0.075 m


def yaw_of(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_yaw_frame(vec: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1], vec[..., 2]], axis=-1)


def segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of ``point`` from the segments a[i] -> b[i]."""
    ab = b - a
    t = np.clip(np.sum((point - a) * ab, axis=-1) / np.maximum(np.sum(ab * ab, axis=-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(a + t[..., None] * ab - point, axis=-1)


def spread(values, digits: int = 2) -> str:
    if len(values) == 0:
        return "none"
    q = np.percentile(np.asarray(values, dtype=float), [0, 50, 100])
    return f"{q[1]:.{digits}f} [{q[0]:.{digits}f}, {q[2]:.{digits}f}]"


def main():
    cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)
    if not args_cli.keep_curriculum:
        cfg.curriculum = None  # the final throw distribution
    if getattr(cfg.events, "push_robot", None) is not None:
        cfg.events.push_robot = None
    cfg.observations.policy.enable_corruption = False
    cmd_cfg = cfg.commands.ball_throw
    cmd_cfg.unreachable_share = args_cli.share
    cmd_cfg.show_parked_ball_prob = 1.0
    cmd_cfg.parked_ball_sway = 0.0
    cmd_cfg.obs_dropout_prob = 0.0
    cfg.commands.motion.start_pose_prob = 0.0  # the robot is pinned to the reference anyway
    env = gym.make(args_cli.task, cfg=cfg)
    env.reset()
    ue = env.unwrapped
    cmd, motion = ue.command_manager.get_term("ball_throw"), ue.command_manager.get_term("motion")
    robot, ball = ue.scene["robot"], ue.scene["ball"]
    action_term = ue.action_manager.get_term(ue.action_manager.active_terms[0])
    shoulder_ids = robot.find_bodies(SHOULDERS, preserve_order=True)[0]
    tm = ue.termination_manager
    radius = float(cfg.scene.ball.spawn.radius)
    loss_height = float(cmd_cfg.loss_height)
    zeros6 = torch.zeros(ue.num_envs, 6, device=ue.device)

    def pin() -> torch.Tensor:
        """Put the robot into the reference's pose; return the action whose joint targets are the reference's."""
        joint_pos = motion.joint_pos
        robot.write_root_state_to_sim(torch.cat([motion.body_pos_w[:, 0], motion.body_quat_w[:, 0], zeros6], dim=-1))
        robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
        return (joint_pos - action_term._offset) / action_term._scale

    keys = ("reset", "cycle", "launched", "since_throw", "flight_time", "unreachable", "not_in_play", "armed", "fixed",
            "ball_pos", "ball_vel", "root_pos", "root_quat", "shoulders", "frames", "time_steps", "stand_still",
            "confirmed", "failed", "meas_pos", "meas_valid", "shown")
    rec = {k: [] for k in keys}
    ends: dict[str, int] = {}
    end_reason = np.full((args_cli.steps, ue.num_envs), "", dtype=object)
    action = pin()
    for step in range(args_cli.steps):
        env.step(action)
        reset = ue.episode_length_buf == 0
        if reset.any():
            ids = reset.nonzero().flatten()
            reasons = {name: tm.get_term(name)[ids] for name in tm.active_terms}
            for k, i in enumerate(ids.tolist()):
                end_reason[step, i] = next((n for n, v in reasons.items() if bool(v[k])), "unknown")
        values = (
            reset, motion.resample_count, cmd.launched, cmd.time_since_throw, cmd._flight_time, cmd.unreachable,
            cmd.not_in_play, cmd._armed, cmd._unreachable_aim, ball.data.root_pos_w - ue.scene.env_origins,
            ball.data.root_lin_vel_w, robot.data.root_pos_w - ue.scene.env_origins, robot.data.root_quat_w,
            robot.data.body_pos_w[:, shoulder_ids] - ue.scene.env_origins[:, None, :], motion.frames, motion.time_steps,
            motion.stand_still, cmd.confirmed, cmd.throw_failed, cmd._meas_pos_b[:, cmd._meas_index],
            cmd._meas_valid[:, cmd._meas_index], cmd._show_parked,
        )
        for key, value in zip(keys, values):
            rec[key].append(value.clone().cpu().numpy())
        action = pin()
    R = {k: np.array(v) for k, v in rec.items()}
    dt = float(ue.step_dt)
    stand_frame = int(motion._stand_frame)

    # ── materials ──
    ball_restitution = ball.root_physx_view.get_material_properties()[:, 0, 2].cpu().numpy()
    view = robot.root_physx_view
    materials = view.get_material_properties().cpu().numpy()
    counts = [robot._physics_sim_view.create_rigid_body_view(p).max_shapes for p in view.link_paths[0]]
    starts = [sum(counts[:b]) for b in range(len(counts))]
    foot_shapes = [k for b in robot.find_bodies(FEET, preserve_order=True)[0] for k in range(starts[b], starts[b] + counts[b])]
    other_shapes = [k for k in range(materials.shape[1]) if k not in foot_shapes]
    floor = cfg.scene.terrain.physics_material

    # ── throws ──
    throws = []
    T, N = R["launched"].shape
    for e in range(N):
        launches = [t for t in range(1, T) if R["launched"][t, e] and not R["launched"][t - 1, e] and not R["reset"][t, e]]
        for t0 in launches:
            t1 = t0 + 1
            while t1 < T and not R["reset"][t1, e] and R["cycle"][t1, e] == R["cycle"][t0, e]:
                t1 += 1
            if t1 >= T:
                continue  # cut off by the end of the recording
            fixed = R["fixed"][t0, e]  # what the kind fixes of the aim point: forward, left, height (NaN: nothing)
            if not R["unreachable"][t0, e]:
                kind = "reachable"
            elif not np.isnan(fixed[1]):
                kind = "lateral"
            elif fixed[0] < 0.0:
                kind = "over"
            else:
                kind = "short"
            span = slice(t0, t1)
            pos, vel = R["ball_pos"][span, e], R["ball_vel"][span, e]
            yaw = yaw_of(R["root_quat"][span, e])
            rel = to_yaw_frame(pos - R["root_pos"][span, e], yaw)
            throw = {"kind": kind, "env": e, "step": t0, "confirmed": bool(R["confirmed"][span, e].any()),
                     "not_in_play": bool(R["not_in_play"][t0, e]), "shown": bool(R["shown"][t0, e]),
                     "end": end_reason[t1, e] if R["reset"][t1, e] else "cycle_end"}
            # the planned arrival, interpolated between the two control steps around it
            # the command counts the launch step itself, when the ball has not flown yet: one step less is the flight
            since, flight = R["since_throw"][span, e] - dt, float(R["flight_time"][t0, e])
            after = np.nonzero(since >= flight)[0]
            if len(after) and after[0] > 0:
                k = after[0]
                w = (flight - since[k - 1]) / max(since[k] - since[k - 1], 1e-9)
                throw["arrival"] = (rel[k - 1] + w * (rel[k] - rel[k - 1])).tolist()
            # closest approach to a shoulder joint until the ball is lost
            lost = np.nonzero(R["failed"][span, e])[0]
            last = int(lost[0]) if len(lost) else len(pos) - 1
            if last >= 1:
                shoulders = R["shoulders"][span, e]
                throw["shoulder_distance"] = float(min(
                    segment_distance(shoulders[: last, s], pos[:last], pos[1 : last + 1]).min() for s in range(2)
                ))
            # the first impact on the floor: vertical speed after / before it, each taken to the floor by the fall
            for k in range(1, len(pos)):
                if vel[k - 1, 2] < 0.0 < vel[k, 2] and pos[k, 2] < 0.4:
                    speed_in = np.sqrt(vel[k - 1, 2] ** 2 + 2.0 * GRAVITY * max(pos[k - 1, 2] - radius, 0.0))
                    speed_out = np.sqrt(max(vel[k, 2] ** 2 + 2.0 * GRAVITY * (pos[k, 2] - radius), 0.0))
                    throw["rebound"] = float(speed_out / speed_in)
                    throw["rebound_expected"] = float(ball_restitution[e] * floor.restitution)
                    throw["floor_contact"] = rel[k, :2].tolist()
                    # is the contact marked as the loss at this step, and would the height rule alone have seen it?
                    throw["loss_at_contact"] = bool(R["failed"][span, e][k])
                    throw["below_loss_height"] = bool((pos[: k + 1, 2] < loss_height).any())
                    break
            # the reported ball around the release: a measurement at every step, and how far it moves per step
            same_cycle = t0 >= 30 and R["cycle"][t0 - 30, e] == R["cycle"][t0, e] and not R["reset"][t0 - 30 : t0, e].any()
            if throw["shown"] and same_cycle and t1 > t0 + 6:
                window = slice(t0 - 26, t0 + 6)
                reported = R["meas_pos"][window, e]
                steps = np.linalg.norm(np.diff(reported, axis=0), axis=-1) / dt
                throw["report_gap_steps"] = int((~R["meas_valid"][window, e]).sum())
                throw["report_speed"] = steps[-10:].tolist()  # the steps ending 4 before the launch ... 5 after it
                true_rel = to_yaw_frame(R["ball_pos"][t0, e] - R["root_pos"][t0, e], yaw_of(R["root_quat"][t0, e]))
                throw["report_at_release"] = float(np.linalg.norm(R["meas_pos"][t0, e] - true_rel))
                throw["rest_distance"] = float(np.linalg.norm(reported[0] - R["meas_pos"][t0, e]))
            throws.append(throw)
            ends[throw["end"]] = ends.get(throw["end"], 0) + 1

    # ── the standing reference ──
    stand = R["stand_still"]
    expected = np.minimum(R["time_steps"], stand_frame)
    stand_wrong = int((stand & (R["frames"] != expected)).sum())
    free_wrong = int((~stand & (R["frames"] != R["time_steps"])).sum())
    # a cycle whose throw is beyond reach and still ahead (armed) or launched must have the standing reference
    should_stand = R["unreachable"] & (R["armed"] | R["launched"])
    missing = int((should_stand & ~stand).sum())

    print(f"[out of play] {args_cli.task}: {T} steps x {N} robots pinned to the reference, {len(throws)} throws, "
          f"share beyond reach {args_cli.share}", flush=True)
    summary = {"task": args_cli.task, "steps": T, "num_envs": N, "throws": len(throws), "ends": ends, "kinds": {}}
    for kind in ("lateral", "short", "over", "reachable"):
        sel = [t for t in throws if t["kind"] == kind]
        if not sel:
            continue
        arrival = np.array([t["arrival"] for t in sel if "arrival" in t])
        shoulder = [t["shoulder_distance"] for t in sel if "shoulder_distance" in t]
        contact = np.array([t["floor_contact"] for t in sel if "floor_contact" in t])
        entry = {
            "throws": len(sel),
            "confirmed": sum(t["confirmed"] for t in sel),
            "not_in_play": sum(t["not_in_play"] for t in sel),
            "shoulder_distance_min": float(np.min(shoulder)) if shoulder else None,
            "shoulder_distance_median": float(np.median(shoulder)) if shoulder else None,
            "ends": {name: sum(t["end"] == name for t in sel) for name in sorted({t["end"] for t in sel})},
        }
        print(f"  {kind:9s} {len(sel):4d} throws, confirmed {entry['confirmed']}, not in play {entry['not_in_play']}, "
              f"ends {entry['ends']}")
        if len(arrival):
            entry["arrival_forward"], entry["arrival_side"], entry["arrival_up"] = (
                [float(np.min(v)), float(np.median(v)), float(np.max(v))]
                for v in (arrival[:, 0], np.abs(arrival[:, 1]), arrival[:, 2])
            )
            print(f"            at the planned arrival, from the root: forward {spread(arrival[:, 0])} m, to the side "
                  f"{spread(np.abs(arrival[:, 1]))} m, up {spread(arrival[:, 2])} m (median [min, max])")
        if shoulder:
            entry["shoulder_distance_p05"] = float(np.percentile(shoulder, 5))
            entry["shoulder_within_reach"] = int(np.sum(np.asarray(shoulder) < REACH))
            print(f"            closest to a shoulder joint in flight: {spread(shoulder)} m, 5th percentile "
                  f"{entry['shoulder_distance_p05']:.2f} m, closer than {REACH} m: {entry['shoulder_within_reach']}")
        if len(contact):
            entry["floor_contact_forward"] = [float(np.min(contact[:, 0])), float(np.median(contact[:, 0])), float(np.max(contact[:, 0]))]
            print(f"            first floor contact: forward {spread(contact[:, 0])} m, to the side "
                  f"{spread(np.abs(contact[:, 1]))} m")
        summary["kinds"][kind] = entry

    print(f"  reference: stand-still steps {int(stand.sum())}, of them with a moving frame {stand_wrong}; other steps "
          f"with a frame off the clip time {free_wrong}; steps of a throw beyond reach without stand-still {missing} "
          f"(stand frame {stand_frame})")
    summary["reference"] = {"stand_steps": int(stand.sum()), "stand_wrong": stand_wrong, "free_wrong": free_wrong,
                            "missing": missing}

    shown = [t for t in throws if "report_speed" in t]
    if shown:
        speeds = np.array([t["report_speed"] for t in shown])
        gaps = sum(t["report_gap_steps"] for t in shown)
        print(f"  reported ball around the release ({len(shown)} throws): steps without a measurement {gaps}; reported "
              f"position at the launch step {spread([t['report_at_release'] for t in shown], 3)} m from the ball; the hand "
              f"rests {spread([t['rest_distance'] for t in shown])} m from the release point")
        print("            speed of the reported ball per control step [m/s], median over the throws, steps ending "
              "4 before the launch ... 5 after it:\n            " + "  ".join(f"{v:.2f}" for v in np.median(speeds, axis=0)))
        summary["report"] = {"throws": len(shown), "gap_steps": gaps, "speed_median": np.median(speeds, axis=0).tolist(),
                             "at_release_max": float(max(t["report_at_release"] for t in shown))}

    contacts = [t for t in throws if "loss_at_contact" in t]
    if contacts:
        marked = sum(t["loss_at_contact"] for t in contacts)
        by_height = sum(t["below_loss_height"] for t in contacts)
        print(f"  first floor contact ({len(contacts)} throws): marked as the loss at that step in {marked}; the ball "
              f"was below loss_height ({loss_height} m) at a control step up to there in {by_height} (what the height "
              f"rule alone sees); floor_ends_throw = {cmd_cfg.floor_ends_throw}")
        summary["floor_contact"] = {"throws": len(contacts), "marked": marked, "below_loss_height": by_height}
    rebounds = np.array([(t["rebound"], t["rebound_expected"]) for t in throws if "rebound" in t])
    print(f"  materials: floor restitution {floor.restitution} ({floor.restitution_combine_mode}), ball restitution "
          f"{ball_restitution.min():.2f}-{ball_restitution.max():.2f}, feet shapes "
          f"{materials[:, foot_shapes, 2].min():.2f}-{materials[:, foot_shapes, 2].max():.2f}, other robot shapes "
          f"{materials[:, other_shapes, 2].min():.2f}-{materials[:, other_shapes, 2].max():.2f}")
    summary["materials"] = {
        "floor_restitution": float(floor.restitution),
        "ball_restitution": [float(ball_restitution.min()), float(ball_restitution.max())],
        "feet_restitution": [float(materials[:, foot_shapes, 2].min()), float(materials[:, foot_shapes, 2].max())],
        "other_restitution": [float(materials[:, other_shapes, 2].min()), float(materials[:, other_shapes, 2].max())],
    }
    if len(rebounds):
        ratio = rebounds[:, 0] / np.maximum(rebounds[:, 1], 1e-6)
        print(f"  first rebound from the floor ({len(rebounds)} throws): vertical speed after / before "
              f"{spread(rebounds[:, 0])}; expected (ball x floor) {spread(rebounds[:, 1])}; measured / expected "
              f"{spread(ratio)}")
        summary["rebound"] = {"throws": len(rebounds), "measured_median": float(np.median(rebounds[:, 0])),
                              "expected_median": float(np.median(rebounds[:, 1])),
                              "ratio": [float(np.min(ratio)), float(np.median(ratio)), float(np.max(ratio))]}
    if args_cli.keep_curriculum:
        logged = {k: float(v) for k, v in ue.extras.get("log", {}).items() if k.startswith("Curriculum/")}
        print("  curriculum terms at the end: " + ", ".join(f"{k[11:]} {v:.3f}" for k, v in sorted(logged.items())))
        summary["curriculum"] = logged
    with open(args_cli.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[out of play] -> {args_cli.out}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)  # Kit's shutdown can hang
