"""Reference motion clips and their recorded ball throws (Phase 1 and Unified).

Clips are BeyondMimic-style ``.npz`` files (``fps``, ``joint_pos``, ``joint_vel``, ``body_pos_w``, ``body_quat_w``,
``body_lin_vel_w``, ``body_ang_vel_w``) with joints and bodies in the Isaac articulation order of the G1 29-DoF asset.
The group's dataset (GitLab ``pg-681-h-react/data/imitation-data``, folder ``isaaclab/``) pairs every clip
``g1/<name>.npz`` with a VICON recording ``ball/<name>.npz`` of the same take. The recording carries its own
retarget (``dof_pos``, ``root_pos``, ``root_rot_xyzw`` at 120 Hz) in the VICON world frame, the ball trajectory and
the catch moment (``ball_catch_time_s``), but neither its time window nor its frame matches the clip.
:func:`compute_catch_info` aligns the two and checks the alignment against the human body points of the recording
(:func:`compare_with_human`).

Clip directory search order (first hit wins):

1. ``$HREACT_MOTION_DIR`` (ball recordings: ``$HREACT_BALL_DIR``, default ``<motion dir>/../ball``)
2. ``<repo>/data/imitation/g1`` (local copy, ``*.npz`` is gitignored)
3. ``<repo>/../imitation-data/isaaclab/g1`` (the dataset repository cloned next to this one)
4. ``phase1/motions/*.npz`` (drop-in folder of the single-clip pipeline, no ball recordings)

Only numpy is imported here, so ``scripts/mimic/catch_info.py`` can use this module without Isaac Sim.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

try:
    from .rubber_hand import PALM_POINTS
except ImportError:  # loaded by file path (numpy-only scripts): load the sibling module the same way
    import importlib.util

    _spec = importlib.util.spec_from_file_location("rubber_hand", Path(__file__).with_name("rubber_hand.py"))
    _rubber_hand = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_rubber_hand)
    PALM_POINTS = _rubber_hand.PALM_POINTS

REPO_ROOT = Path(__file__).resolve().parents[5]
PHASE1_MOTION_DIR = Path(__file__).resolve().parent / "robots" / "g1_29dof" / "phase1" / "motions"

# validity limits of an aligned recording (see compute_catch_info)
MAX_JOINT_RMSE = 0.5  # rad, joint-angle mismatch between the two retargets of the take
MAX_TRANSLATION_STD = 0.2  # m, spread of the recording-to-clip offset over the overlap
MAX_YAW_STD = 5.0  # deg
MAX_BALL_HANDS_DISTANCE = 0.3  # m, ball centre to the wrist midpoint of the clip at the catch moment
FLIGHT_TIME_RANGE = (0.3, 1.5)  # s
MIN_CATCH_TIME = 0.3  # s into the clip
MAX_ARM_RMSE = 0.10  # m, worst clip elbow/hand vs the scaled human point (clean clips <= 0.07 m, rejected 0.11-0.22 m)
ARM_MIDLINE = 0.05  # m: points closer than this to the body's midline do not count for the side check

# ── TEMPORARY, for the current dataset only (imitation-data e1704e4, isaaclab/g1) ────────────────────────────────────
# Its clips sit about 4.5 cm too low: the lowest link origin (ankle roll) is at -1.2 cm in every clip, where the standing
# robot has it at about +3.3 cm, so its soles are in the ground and a robot standing on the ground is 4.5 cm higher
# than its reference (Phase 1 run of 2026-10-28; cause presumably the export of the clips, see the spec, Section 5.2).
# Phase 1 and Unified lift the clips (MotionCommandCfg.clip_lift) and the recorded catch points (catch_data(lift=...))
# by this much when they load them. Remove with a re-exported dataset: delete this constant and every use of it
# (grep TEMP_CLIP_LIFT); clip_lift and lift then stay at their default 0.
TEMP_CLIP_LIFT = 0.045  # m

# G1 29-DoF asset (UNITREE_G1_29DOF_MIMIC_CFG): joint order and body indices of the clips, confirmed against the asset
# by scripts/mimic/check_npz_fk.py; here for the numpy-only scripts and the task configs
G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "waist_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint", "left_knee_joint",
    "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint",
    "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
    "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
G1_HAND_BODY_INDEXES = [28, 29]  # left_wrist_yaw_link, right_wrist_yaw_link
# Body order of the clips: the asset's articulation order, i.e. the root followed by the child link of each joint in
# joint order (PhysX numbers the inbound joint of link k as joint k - 1). Consistent with the hands at 28/29 and the
# elbows at 22/23 (G1_ARM_POINTS); scripts/mimic/check_mirror.py checks it by forward kinematics against a G1 MJCF.
G1_BODY_NAMES = ["pelvis"] + [
    "torso_link" if j == "waist_pitch_joint" else j.removesuffix("_joint") + "_link" for j in G1_JOINT_NAMES
]

# ── Where the ball is held (since 2026-11-01) ─────────────────────────────────────────────────────────────────────
# The hold point is the palm midpoint of the reference (rubber_hand.PALM_POINTS of both hands) plus this much upward:
# the ball rests between the palms and above them. Unified throws at it (catch_data(aim_at_palms=...)) and holds the
# ball there (SyncedBallCommand, one hold point per clip). The wrist midpoint + 0.08 m aimed at until then lies 0.07 m
# behind the palms (median over the clips), at the heel of the hands.
HOLD_ABOVE_PALMS = 0.05  # m
# Fixed hold point for a task without a reference (Advanced), relative to the pelvis in its yaw frame: median over the
# 84 clips with a usable catch of their hold points (x 0.259, y 0.028, z 0.235 m, measured 2026-11-01), lateral on the
# centre line. The clips' hold points spread by 0.09 m around it (median distance; 90 % within 0.19 m).
G1_HOLD_POINT = (0.26, 0.0, 0.235)
# clip body index and the human body point of the recording it is compared with (compare_with_human)
G1_ARM_POINTS = {
    "left elbow": (22, "LeftForeArm"),
    "right elbow": (23, "RightForeArm"),
    "left hand": (28, "LeftPalm"),
    "right hand": (29, "RightPalm"),
}


def is_lfs_pointer(path: str | os.PathLike) -> bool:
    """Whether ``path`` is a Git-LFS pointer file instead of the real content."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def _npz_files(directory: str | os.PathLike) -> list[str]:
    files = sorted(glob.glob(os.path.join(directory, "*.npz")))
    pointers = [f for f in files if is_lfs_pointer(f)]
    if pointers:
        raise RuntimeError(
            f"{len(pointers)} of {len(files)} .npz files in {directory} are Git-LFS pointer files, not data. "
            "Run `git lfs pull` in the dataset repository (or copy the real files)."
        )
    return files


def find_motion_data() -> tuple[list[str], str | None, str]:
    """Locate the reference clips.

    Returns:
        (clip files, directory of the paired ball recordings or ``None``, human-readable source).
        The clip list is empty if nothing was found.
    """
    candidates: list[tuple[str, str | None, str]] = []
    if os.environ.get("HREACT_MOTION_DIR"):
        candidates.append((os.environ["HREACT_MOTION_DIR"], os.environ.get("HREACT_BALL_DIR"), "$HREACT_MOTION_DIR"))
    candidates.append((str(REPO_ROOT / "data" / "imitation" / "g1"), None, "data/imitation"))
    candidates.append((str(REPO_ROOT.parent / "imitation-data" / "isaaclab" / "g1"), None, "../imitation-data"))
    for directory, ball_dir, label in candidates:
        if not os.path.isdir(directory):
            continue
        files = _npz_files(directory)
        if files:
            ball_dir = ball_dir or os.path.join(os.path.dirname(os.path.normpath(directory)), "ball")
            return files, (ball_dir if os.path.isdir(ball_dir) else None), f"{label} ({directory})"
    if PHASE1_MOTION_DIR.is_dir():
        files = _npz_files(PHASE1_MOTION_DIR)
        if files:
            return files, None, f"phase1/motions ({PHASE1_MOTION_DIR})"
    return [], None, "none"


def ball_file_for(clip_file: str, ball_dir: str | None) -> str | None:
    """The recording that shares the clip's file name, if any."""
    if ball_dir is None:
        return None
    path = os.path.join(ball_dir, os.path.basename(clip_file))
    return path if os.path.isfile(path) else None


def _yaw_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rot_z(p: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]], axis=-1)


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by the quaternions ``q`` (w, x, y, z), broadcast over the leading dimensions."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def palm_midpoint(clip: np.lib.npyio.NpzFile, frame: int, hand_body_indexes: Sequence[int]) -> np.ndarray:
    """Midpoint of the two palm centres (``rubber_hand.PALM_POINTS``) in a clip frame, in the clip's frame (m)."""
    hands = list(hand_body_indexes)
    pos = clip["body_pos_w"][frame, hands]
    quat = clip["body_quat_w"][frame, hands]
    return (pos + _quat_apply(quat, np.asarray(PALM_POINTS, dtype=np.float64))).mean(axis=0)


def hold_point_b(
    clip: np.lib.npyio.NpzFile, frame: int, hand_body_indexes: Sequence[int], above: float = HOLD_ABOVE_PALMS
) -> list[float]:
    """Hold point of a clip frame (palm midpoint raised by ``above``) relative to the pelvis, in the pelvis' yaw frame.

    A height offset of the clips (``TEMP_CLIP_LIFT``) cancels out here: pelvis and palms are lifted alike.
    """
    point = palm_midpoint(clip, frame, hand_body_indexes) + np.array([0.0, 0.0, above])
    pelvis = clip["body_pos_w"][frame, 0]
    return [float(x) for x in _rot_z(point - pelvis, -_yaw_wxyz(clip["body_quat_w"][frame, 0]))]


# ── Left-right mirrored clips (Unified 7) ─────────────────────────────────────────────────────────────────────────────
# While waiting the robot turned 6-11 deg to the left, and the clips' hold point sits 3.4 cm left of the pelvis on
# average: the data has a side. Every clip can additionally be used mirrored (MotionCommandCfg.motion_mirrored,
# catch_data(mirrored=...)), mirrored in memory when it is loaded; nothing is written to the dataset.
#
# Mirror plane: the vertical plane x = 0 of the clip frame (x -> -x). The clips face -y (pelvis yaw -88 to -99 deg,
# pelvis at x 0.08-0.36 m, y 1.8-2.0 m), so this plane runs along the person's facing direction: a mirrored clip keeps
# its heading (yaw psi -> 180 deg - psi, e.g. -93 -> -87 deg) and lands 0.2-0.7 m from the original. Mirroring y -> -y
# is kinematically as valid but turns the clip by about 180 deg and moves it by 3.8 m (a camera set up for the
# original clips would then see the robot's back). Any vertical plane gives the same motion up to a yaw rotation.
#
# Reflection M_w (world axis MIRROR_AXIS negated) of a body with orientation R: the mirrored body is the partner link
# (left <-> right) with orientation M_w R M_b, where M_b negates the link's own lateral axis y. This is not the
# conjugation M_w R M_w: that holds only when the mirror plane is the body's own sagittal plane, which for our clips
# (facing -y, plane x = 0) it is not. The left and right link frames of the G1 are mirror images in y (all links aligned
# with the pelvis at zero angles, the hip-roll and knee offsets are pitch rotations, joint axes along x, y or z), so a
# joint rotation by q about its axis u becomes a rotation by -q about M_b u on the partner joint: roll (x) and yaw (z)
# joints change sign, pitch (y) joints keep it. Knee and elbow are pitch joints (axis y in the asset). Angular
# velocities are pseudovectors: w -> det(M_w) M_w w = -M_w w.
MIRROR_AXIS = 0


def _mirror_name(name: str) -> str:
    return name.replace("left_", "#").replace("right_", "left_").replace("#", "right_")


G1_JOINT_MIRROR_INDEX = [G1_JOINT_NAMES.index(_mirror_name(n)) for n in G1_JOINT_NAMES]
"""Per joint (Isaac order) the index of its mirror partner (left <-> right, waist joints their own)."""
G1_JOINT_MIRROR_SIGN = [-1.0 if ("_roll_" in n or "_yaw_" in n) else 1.0 for n in G1_JOINT_NAMES]
"""Per joint the sign its angle gets in the mirrored clip: -1 for roll and yaw joints, +1 for pitch, knee and elbow."""
G1_BODY_MIRROR_INDEX = [G1_BODY_NAMES.index(_mirror_name(n)) for n in G1_BODY_NAMES]
"""Per body (Isaac order) the index of its mirror partner."""
# a joint whose axis the name does not give must be one whose axis is known (pitch, y): a new joint has to be added here
assert {n for n in G1_JOINT_NAMES if not any(a in n for a in ("_roll_", "_pitch_", "_yaw_"))} == {
    "left_knee_joint", "right_knee_joint", "left_elbow_joint", "right_elbow_joint"
}

# quaternion (w, x, y, z) of M_w M_b, a rotation: the identity for the plane y = 0, a half turn about z for x = 0
_MIRROR_FRAME_QUAT = {0: (0.0, 0.0, 0.0, 1.0), 1: (1.0, 0.0, 0.0, 0.0)}


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def mirror_clip(clip, axis: int = MIRROR_AXIS) -> dict[str, np.ndarray]:
    """The clip mirrored left-right (see ``MIRROR_AXIS``): joints and bodies swapped with their partners, signs of
    roll and yaw joints flipped, body states reflected across the vertical plane where world ``axis`` is zero.

    Takes a loaded clip (``np.load`` result or dict, all 30 bodies of the asset; mirror before selecting bodies, the
    left/right swap needs both sides) and returns a new dict with the same keys, shapes and dtypes. Only sign flips and
    permutations, so mirroring twice gives the original exactly. Heights are untouched, so a lift (``clip_lift``) and
    the held frames of the wait-and-hold cycle commute with it.
    """
    assert axis in _MIRROR_FRAME_QUAT, "the mirror plane must be vertical (axis 0 or 1)"
    num_bodies = clip["body_pos_w"].shape[1]
    assert num_bodies == len(G1_BODY_NAMES), f"mirroring needs all {len(G1_BODY_NAMES)} bodies, the clip has {num_bodies}"
    joints, bodies = G1_JOINT_MIRROR_INDEX, G1_BODY_MIRROR_INDEX
    out = {"fps": np.array(clip["fps"])}
    for key in ("joint_pos", "joint_vel"):
        data = clip[key]
        out[key] = data[:, joints] * np.asarray(G1_JOINT_MIRROR_SIGN, dtype=data.dtype)
    for key, sign in (("body_pos_w", 1.0), ("body_lin_vel_w", 1.0), ("body_ang_vel_w", -1.0)):
        data = clip[key]
        flip = np.full(3, sign, dtype=data.dtype)
        flip[axis] = -sign
        out[key] = data[:, bodies] * flip
    quat = clip["body_quat_w"][:, bodies]
    # M_b R M_b (reflection across the link's own x-z plane): (w, -x, y, -z); then M_w M_b R M_b
    conj = quat * np.asarray([1.0, -1.0, 1.0, -1.0], dtype=quat.dtype)
    out["body_quat_w"] = _quat_mul(np.asarray(_MIRROR_FRAME_QUAT[axis], dtype=quat.dtype), conj).astype(quat.dtype)
    return out


def mirror_catch_entry(entry: dict, axis: int = MIRROR_AXIS) -> dict:
    """A :func:`catch_data` entry for the mirrored clip: catch point reflected in the clip frame like the clip (the
    lift is a height and commutes), hold point negated laterally (it lives in the pelvis' yaw frame, where the
    reflection is y -> -y whatever the world plane); catch and flight time stay."""
    out = dict(entry)
    if entry.get("catch_point") is not None:
        out["catch_point"] = [float(-x) if k == axis else float(x) for k, x in enumerate(entry["catch_point"])]
    if entry.get("hold_point") is not None:
        x, y, z = entry["hold_point"]
        out["hold_point"] = [float(x), float(-y), float(z)]
    return out


# ── The thrower's wind-up (Unified 7) ───────────────────────────────────────────────────────────────────────────────
# The recordings mark the ball as visible from the release on, but hold its position before that as well: in the
# thrower's hand, swinging back and forward into the throw (in 0.2 s it gains 4.7 m/s, median of the takes). VICON sees
# that ball, so a policy that gets the ball before the throw (BallCommandCfg.show_parked_ball_prob) has to see this
# motion and not take it for a throw.
WINDUP_S = 0.5  # s before the release that a path covers
MAX_WINDUP_REACH = 0.9  # m from the release point: farther than a thrower's hand gets within WINDUP_S (take 85: 1.24 m,
#                         the ball comes up from 0.83 m below the release point; the other takes stay within 0.78 m)
MIN_FLIGHT_FRAMES = 20  # recording frames of flight a take needs, as in the analysis of 2026-11-20


def windup_paths(ball_files: Sequence[str], step_dt: float = 0.02, duration_s: float = WINDUP_S) -> list[dict]:
    """The ball's path in the thrower's hand before the release, per recording that has one.

    Each entry: ``path`` (frames, 3), the ball's offset from the release point at the control steps before the release
    (one frame per ``step_dt``, the last one the release itself = (0, 0, 0)), as [along the horizontal direction of the
    throw, to its left, up] in m; ``release_speed`` (m/s), the mean speed over the first 0.05 s of the flight, to
    scale a path to another throw; ``file``. A take with less than ``duration_s`` of data before its release starts
    with the ball resting where its data begins.
    """
    frames = int(round(duration_s / step_dt))
    out = []
    for path in ball_files:
        if path is None:
            continue
        rec = np.load(path)
        if "ball_pos" not in rec or "ball_visible" not in rec:
            continue
        fps = float(np.asarray(rec["fps"]).reshape(-1)[0])
        visible = np.flatnonzero(rec["ball_visible"])
        pos = np.asarray(rec["ball_pos"], dtype=np.float64)
        ahead = int(round(0.05 * fps))
        if len(visible) < MIN_FLIGHT_FRAMES or visible[0] < ahead or not np.isfinite(pos[: visible[0] + ahead + 1]).all():
            continue
        release = int(visible[0])  # first frame of the flight
        velocity = (pos[release + ahead] - pos[release]) * fps / ahead
        horizontal = float(np.linalg.norm(velocity[:2]))
        if horizontal < 0.5:  # no direction of the throw to speak of
            continue
        heading = velocity[:2] / horizontal
        left = np.array([-heading[1], heading[0]])
        # the ball at every control step before the release, the release last, interpolated between the recording's
        # frames (120 Hz against 50 Hz: the nearest frame would make the steps alternately long and short); before
        # the data begins: its first frame
        times = release / fps - np.arange(frames, -1, -1) * step_dt
        recorded = np.arange(release + 1) / fps
        at_steps = np.stack([np.interp(times, recorded, pos[: release + 1, k]) for k in range(3)], axis=-1)
        rel = at_steps - pos[release]
        local = np.stack([rel[:, :2] @ heading, rel[:, :2] @ left, rel[:, 2]], axis=-1)
        if np.linalg.norm(local, axis=-1).max() > MAX_WINDUP_REACH:
            continue
        out.append({"path": local.tolist(), "release_speed": float(np.linalg.norm(velocity)), "file": os.path.basename(path)})
    return out


def align_recording(clip: np.lib.npyio.NpzFile, rec: np.lib.npyio.NpzFile, joint_names: Sequence[str]) -> dict | None:
    """Time alignment of a recording with its clip by the best joint-angle match.

    Returns ``None`` if the recording lacks clip joints or does not overlap the clip, else a dict with ``shift``
    (clip frame of the recording's first resampled frame), ``fps``, ``window_times`` / ``window_q`` (the recording's
    joints resampled to the clip's frame period, in the clip's joint order), the overlap ``j0:j1`` in window frames
    and the ``rmse`` over it.
    """
    fps = float(np.asarray(clip["fps"]).reshape(-1)[0])
    joint_pos = clip["joint_pos"].astype(np.float64)
    num_frames = joint_pos.shape[0]
    rec_fps = float(np.asarray(rec["fps"]).reshape(-1)[0])
    rec_names = [str(n) for n in rec["joint_names"]]
    if any(n not in rec_names for n in joint_names):
        return None
    rec_q = rec["dof_pos"][:, [rec_names.index(n) for n in joint_names]].astype(np.float64)
    rec_times = np.arange(rec_q.shape[0]) / rec_fps
    window_times = np.arange(0.0, rec_times[-1] + 1e-9, 1.0 / fps)
    window_q = np.stack([np.interp(window_times, rec_times, rec_q[:, k]) for k in range(rec_q.shape[1])], axis=-1)
    num_window = len(window_times)

    best_rmse, best_shift = np.inf, None
    for shift in range(-num_window + 1, num_frames):  # window frame j sits at clip frame shift + j
        j0, j1 = max(0, -shift), min(num_window, num_frames - shift)
        if j1 - j0 < num_window // 2:
            continue
        err = window_q[j0:j1] - joint_pos[shift + j0 : shift + j1]
        rmse = float(np.sqrt(np.mean(err**2)))
        if rmse < best_rmse:
            best_rmse, best_shift = rmse, shift
    if best_shift is None:
        return None
    j0, j1 = max(0, -best_shift), min(num_window, num_frames - best_shift)
    return {"shift": best_shift, "fps": fps, "rec_fps": rec_fps, "rec_times": rec_times, "window_times": window_times,
            "window_q": window_q, "j0": j0, "j1": j1, "rmse": best_rmse}


def compare_with_human(
    clip: np.lib.npyio.NpzFile, rec: np.lib.npyio.NpzFile, alignment: dict, points: dict = G1_ARM_POINTS
) -> dict:
    """Compare the clip's elbows and hands with the human elbows and palms of its recording over the aligned overlap.

    Robot points relative to the clip's pelvis in its yaw frame, human points relative to the hips in the recording
    root's yaw frame, scaled to the robot by one least-squares factor per clip. A wrong time alignment (or arm data in
    the wrong joints) moves the robot points away from the human ones.

    Returns:
        Dict with ``scale`` and per point (keys of ``points``) the ``rmse`` (m), the share of frames on the same side
        of the body (``same_side``, frames near the midline excluded) and whether the mirrored human point fits better
        (``other_side_fits_better``).
    """
    idx = np.arange(alignment["shift"] + alignment["j0"], alignment["shift"] + alignment["j1"])
    t = alignment["window_times"][alignment["j0"] : alignment["j1"]]
    rec_t = alignment["rec_times"]
    names = [str(n) for n in rec["human_body_names"]]

    def human(name):
        return np.stack([np.interp(t, rec_t, rec["human_body_pos"][:, names.index(name), k]) for k in range(3)], -1)

    human_yaw = np.interp(t, rec_t, np.unwrap(_yaw_wxyz(rec["root_rot_xyzw"][:, [3, 0, 1, 2]])))
    hips = human("Hips")
    pelvis = clip["body_pos_w"][idx, 0]
    pelvis_yaw = np.unwrap(_yaw_wxyz(clip["body_quat_w"][idx, 0]))
    robot = {k: _rot_z(clip["body_pos_w"][idx, i] - pelvis, -pelvis_yaw) for k, (i, _) in points.items()}
    hum = {k: _rot_z(human(n) - hips, -human_yaw) for k, (_, n) in points.items()}
    scale = sum((robot[k] * hum[k]).sum() for k in points) / sum((hum[k] * hum[k]).sum() for k in points)
    out = {"scale": float(scale)}
    for k in points:
        other = k.replace("left", "#").replace("right", "left").replace("#", "right")
        rmse = float(np.sqrt(np.mean(np.sum((robot[k] - scale * hum[k]) ** 2, -1))))
        rmse_other = float(np.sqrt(np.mean(np.sum((robot[k] - scale * hum[other]) ** 2, -1)))) if other in hum else np.inf
        # sides only count where the point is clearly off the midline (hands meet in the middle at the catch)
        off_mid = (np.abs(robot[k][:, 1]) > ARM_MIDLINE) & (np.abs(scale * hum[k][:, 1]) > ARM_MIDLINE)
        same_side = float(np.mean(np.sign(robot[k][off_mid, 1]) == np.sign(hum[k][off_mid, 1]))) if off_mid.any() else 1.0
        out[k] = {"rmse": rmse, "same_side": same_side, "other_side_fits_better": rmse_other < rmse}
    return out


def compute_catch_info(
    clip_file: str,
    ball_file: str,
    joint_names: Sequence[str],
    hand_body_indexes: Sequence[int],
    hold_settle_s: float = 0.0,
    hold_above: float = HOLD_ABOVE_PALMS,
) -> dict:
    """Align a recording with its clip; return the catch moment and point in the clip's time and frame.

    Time: the recording's window is slid over the clip in clip frames; the offset with the smallest joint-angle
    RMSE wins (both retargets come from the same take). Space: the yaw rotation and translation that map the
    recording's root onto the clip's pelvis, averaged over the overlap. Check: the clip's elbows and hands must
    follow the human ones of the recording (:func:`compare_with_human`, worst point within ``MAX_ARM_RMSE``), else
    the recorded catch point does not belong to the clip's hands. The joint-angle match alone accepted unusual time
    offsets that put the hands 0.12-0.22 m away from the human's (clips 51, 52), and clip 82's right hand drifts
    0.11 m away from the human's although its offset is normal.

    Args:
        clip_file: clip ``.npz`` (Isaac order).
        ball_file: recording ``.npz`` of the same take.
        joint_names: joint names in the clip's (Isaac) order.
        hand_body_indexes: left and right hand body indices in the clip's body order.
        hold_settle_s: the hold point is taken this long after the catch (where Unified starts holding the pose).
        hold_above: height (m) of the hold point above the palm midpoint.

    Returns:
        Dict with ``valid``, ``reason`` and, when the alignment succeeded, ``catch_time`` / ``launch_time`` /
        ``flight_time`` (s into the clip), ``catch_point`` (clip frame, m), ``ball_hands_distance`` (m) and the
        alignment diagnostics ``joint_rmse``, ``arm_rmse``, ``yaw_std_deg``, ``translation_std``, ``offset``. If the
        catch lies inside the clip also ``hands_point`` (wrist midpoint) and ``palm_point`` (palm midpoint) at the
        catch, clip frame, and ``hold_point`` (:func:`hold_point_b`, relative to the pelvis in its yaw frame).
    """
    clip = np.load(clip_file)
    rec = np.load(ball_file)
    alignment = align_recording(clip, rec, joint_names)
    if alignment is None:
        return {"valid": False, "reason": "recording lacks clip joints or does not overlap the clip"}
    fps, rec_fps, rec_times = alignment["fps"], alignment["rec_fps"], alignment["rec_times"]
    best_shift, best_rmse, j0, j1 = alignment["shift"], alignment["rmse"], alignment["j0"], alignment["j1"]
    num_frames = clip["joint_pos"].shape[0]
    offset = best_shift / fps  # clip time of the recording's first frame
    arms = compare_with_human(clip, rec, alignment)

    clip_idx = np.arange(best_shift + j0, best_shift + j1)
    rec_t = alignment["window_times"][j0:j1]
    rec_root = np.stack([np.interp(rec_t, rec_times, rec["root_pos"][:, k]) for k in range(3)], axis=-1)
    rec_yaw = np.interp(rec_t, rec_times, np.unwrap(_yaw_wxyz(rec["root_rot_xyzw"][:, [3, 0, 1, 2]])))
    clip_yaw = np.unwrap(_yaw_wxyz(clip["body_quat_w"][clip_idx, 0]))
    dyaw = np.angle(np.exp(1j * (clip_yaw - rec_yaw)))
    yaw = float(np.angle(np.mean(np.exp(1j * dyaw))))
    yaw_std = float(np.degrees(np.std(np.angle(np.exp(1j * (dyaw - yaw))))))

    def to_clip(p: np.ndarray) -> np.ndarray:
        return _rot_z(p, yaw)

    offsets = clip["body_pos_w"][clip_idx, 0] - to_clip(rec_root)
    translation = offsets.mean(axis=0)
    translation_std = float(np.linalg.norm(offsets.std(axis=0)))

    visible = np.nonzero(rec["ball_visible"])[0]
    if len(visible) == 0:
        return {"valid": False, "reason": "ball never visible"}
    rec_catch = float(np.asarray(rec["ball_catch_time_s"]).reshape(-1)[0])
    catch_time = rec_catch + offset
    launch_time = visible[0] / rec_fps + offset
    catch_frame = int(round(rec_catch * rec_fps))
    catch_point = to_clip(rec["ball_pos"][min(catch_frame, len(rec["ball_pos"]) - 1)]) + translation
    info = {
        "catch_time": catch_time,
        "launch_time": launch_time,
        "flight_time": catch_time - launch_time,
        "catch_point": catch_point.tolist(),
        "joint_rmse": best_rmse,
        "arm_rmse": max(arms[k]["rmse"] for k in G1_ARM_POINTS),
        "yaw_std_deg": yaw_std,
        "translation_std": translation_std,
        "offset": offset,
        "clip_duration": num_frames / fps,
    }
    clip_catch_frame = int(round(catch_time * fps))
    if 0 <= clip_catch_frame < num_frames:
        hands = clip["body_pos_w"][clip_catch_frame, list(hand_body_indexes)].mean(axis=0)
        info["ball_hands_distance"] = float(np.linalg.norm(catch_point - hands))
        info["hands_point"] = hands.tolist()
        info["palm_point"] = palm_midpoint(clip, clip_catch_frame, hand_body_indexes).tolist()
        # hold point in the frame where the held pose starts (Unified holds the pose hold_settle_s after the catch)
        hold_frame = min(num_frames - 1, clip_catch_frame + int(round(hold_settle_s * fps)))
        info["hold_point"] = hold_point_b(clip, hold_frame, hand_body_indexes, hold_above)

    reason = ""
    if best_rmse > MAX_JOINT_RMSE:
        reason = f"joint RMSE {best_rmse:.2f} rad"
    elif translation_std > MAX_TRANSLATION_STD or yaw_std > MAX_YAW_STD:
        reason = f"inconsistent frame offset ({translation_std:.2f} m, {yaw_std:.1f} deg)"
    elif not MIN_CATCH_TIME <= catch_time < info["clip_duration"]:
        reason = f"catch at {catch_time:.2f} s outside the clip ({info['clip_duration']:.2f} s)"
    elif not FLIGHT_TIME_RANGE[0] <= info["flight_time"] <= FLIGHT_TIME_RANGE[1]:
        reason = f"flight time {info['flight_time']:.2f} s"
    elif info.get("ball_hands_distance", np.inf) > MAX_BALL_HANDS_DISTANCE:
        reason = f"ball {info.get('ball_hands_distance', np.inf):.2f} m from the hands at the catch"
    elif info["arm_rmse"] > MAX_ARM_RMSE:
        reason = f"arms {info['arm_rmse']:.2f} m off the human of the recording"
    info["valid"] = not reason
    info["reason"] = reason
    return info


def catch_data(
    clip_files: Sequence[str],
    ball_dir: str | None,
    lift: float = 0.0,
    aim_above_hands: float | None = None,
    aim_at_palms: float | None = None,
    hold_settle_s: float = 0.0,
    hold_above: float = HOLD_ABOVE_PALMS,
    mirrored: Sequence[bool] | None = None,
) -> list[dict]:
    """What the Unified task needs per clip, from :func:`catch_infos` with the G1 asset constants.

    Returns per clip ``valid``, ``reason`` and, for valid clips, ``catch_time`` and ``flight_time`` (s into the clip),
    ``catch_point`` (clip frame, m) and ``hold_point`` (m, relative to the reference pelvis in its yaw frame,
    :func:`hold_point_b` ``hold_settle_s`` after the catch, where Unified starts holding the pose), as plain Python
    values for the env config. ``lift`` (m) is added to the catch point height; it must equal the lift of the clips
    (``MotionCommandCfg.clip_lift``), the catch point lives in their frame.

    By default the catch point is the recorded ball position at the catch. With ``aim_above_hands`` (m) it is instead
    the clip's wrist midpoint at the catch moment, raised by that much: the recording is in the human's scale, the clip
    in the robot's, and at the catch the clip's wrists are about 0.21 m from the recorded ball (0.13 m below it). With
    ``aim_at_palms`` (m, wins over ``aim_above_hands``) it is the clip's palm midpoint at the catch moment raised by
    that much, i.e. the hold point (since 2026-11-01: the ball arrives where it is held).

    ``mirrored`` (per clip, order of ``clip_files``, as ``MotionCommandCfg.motion_mirrored``): the entry of a clip
    that is loaded mirrored gets the mirrored catch and hold point (:func:`mirror_catch_entry`); validity, catch and
    flight time are those of the original take. ``None``: nothing mirrored.
    """
    if mirrored is not None:
        assert len(mirrored) == len(clip_files), f"mirrored has {len(mirrored)} entries for {len(clip_files)} clips"
    data = []
    infos = catch_infos(
        clip_files, ball_dir, G1_JOINT_NAMES, G1_HAND_BODY_INDEXES, hold_settle_s=hold_settle_s, hold_above=hold_above
    )
    for info in infos:
        entry = {"valid": bool(info["valid"]), "reason": str(info["reason"])}
        if info["valid"]:
            entry.update(
                catch_time=float(info["catch_time"]),
                flight_time=float(info["flight_time"]),
                catch_point=_catch_target(info, lift, aim_above_hands, aim_at_palms),
                hold_point=[float(x) for x in info["hold_point"]],
            )
        data.append(entry)
    if mirrored is not None:
        data = [mirror_catch_entry(d) if m else d for d, m in zip(data, mirrored)]
    return data


def _catch_target(info: dict, lift: float, aim_above_hands: float | None, aim_at_palms: float | None) -> list[float]:
    if aim_at_palms is not None:
        point, above = list(info["palm_point"]), aim_at_palms
    elif aim_above_hands is not None:
        point, above = list(info["hands_point"]), aim_above_hands
    else:
        point, above = list(info["catch_point"]), 0.0
    point[2] += lift + above
    return [float(x) for x in point]


def catch_infos(
    clip_files: Sequence[str],
    ball_dir: str | None,
    joint_names: Sequence[str],
    hand_body_indexes: Sequence[int],
    hold_settle_s: float = 0.0,
    hold_above: float = HOLD_ABOVE_PALMS,
) -> list[dict]:
    """:func:`compute_catch_info` for every clip; clips without a recording get ``valid=False``."""
    infos = []
    for clip_file in clip_files:
        ball_file = ball_file_for(clip_file, ball_dir)
        if ball_file is None:
            infos.append({"valid": False, "reason": "no ball recording"})
        else:
            infos.append(
                compute_catch_info(clip_file, ball_file, joint_names, hand_body_indexes, hold_settle_s, hold_above)
            )
    return infos
