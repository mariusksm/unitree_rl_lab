"""Check the left-right mirroring of the reference clips (``motion_data.mirror_clip``, Unified 7).

A sign error in the mirroring crashes nothing, it only trains on a motion that the robot cannot perform or on a ball
that arrives on the wrong side. "Mirroring twice gives the original" holds for any sign convention, so it is only the
first of these checks:

1. Involution: mirroring twice gives every clip back exactly.
2. Velocities: the mirrored velocities must still be the time derivatives of the mirrored positions and orientations
   (catches a wrong sign of the angular velocity, a pseudovector).
3. Forward kinematics (``--mjcf`` and the ``mujoco`` package): the mirrored joint angles, put on a G1 MJCF at the
   mirrored root pose, must reproduce the mirrored body poses as well as the original angles reproduce the original
   poses. Also checks the sign rule against the joint axes of the model and shows that wrong conventions fail.
4. Catch data (needs the ball recordings): the mirrored catch and hold points of ``catch_data(mirrored=...)`` equal the
   points computed from the mirrored clip itself; prints a few clips and the mean lateral hold point.
5. Switch off: ``catch_data`` without mirroring and (with ``torch``) ``MotionLoader`` without mirroring give exactly
   what the committed version (``git show HEAD:...``) gives, and a mirrored ``MotionLoader`` equals the committed one
   fed with the mirrored clips (mirroring commutes with body selection, lift and the wait-and-hold cycle).

numpy only for 1, 2 and 4; ``mujoco`` for 3; ``torch`` for the loader part of 5 (Isaac Lab modules are stubbed).
The authoritative kinematic check is the asset itself, on a workstation:

    python scripts/mimic/check_mirror.py --write_mirrored /tmp/mirrored_clips
    python scripts/mimic/check_npz_fk.py --headless --files /tmp/mirrored_clips/*.npz   # must print RESULT: OK

    python scripts/mimic/check_mirror.py                                   # auto-discovered dataset
    python scripts/mimic/check_mirror.py --mjcf ~/unitree_mjcf/g1/g1.xml   # with forward kinematics
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BC_REL = "source/unitree_rl_lab/unitree_rl_lab/tasks/ball_catching"
BC = REPO / BC_REL


def load_module(name: str, path: Path, package: str | None = None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if package is not None:
        module.__package__ = package
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


md = load_module("motion_data", BC / "motion_data.py")

# the Unified config's catch data arguments (robots/g1_29dof/unified/ball_catch_env_cfg.py)
CATCH_SETTLE_S = 0.3
UNIFIED_BODY_NAMES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link",
    "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]
KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
results: dict[str, str] = {}


def verdict(name: str, ok: bool, detail: str):
    results[name] = ("OK   " if ok else "FAIL ") + detail
    print(f"  -> {'OK' if ok else 'FAIL'}: {detail}")


def quat_mul(a, b):
    return md._quat_mul(a, b)


def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_angle(a, b):
    """Rotation angle (rad) between orientations a and b (sign of the quaternions irrelevant)."""
    d = np.abs(np.sum(a * b, axis=-1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def load(path):
    clip = np.load(path)
    return {k: clip[k] for k in clip.files}


# ── 1. involution ──────────────────────────────────────────────────────────────────────────────────────────────────
def check_involution(clips):
    print("\n[1] mirroring twice gives the original")
    worst = 0.0
    for clip in clips:
        twice = md.mirror_clip(md.mirror_clip(clip))
        for key in KEYS:
            assert twice[key].dtype == clip[key].dtype and twice[key].shape == clip[key].shape
            worst = max(worst, float(np.max(np.abs(twice[key].astype(np.float64) - clip[key]))))
        assert np.array_equal(twice["fps"], clip["fps"])
    verdict("1 involution", worst == 0.0, f"max abs difference over {len(clips)} clips and all keys: {worst:.3g}")


# ── 2. velocities against finite differences ───────────────────────────────────────────────────────────────────────
def ang_vel_fd(quat, fps):
    """World angular velocity from the orientations, central differences (T-2 frames)."""
    q0, q1 = quat[:-2].astype(np.float64), quat[2:].astype(np.float64)
    dq = quat_mul(q1, quat_conj(q0))
    dq = dq * np.where(dq[..., :1] < 0.0, -1.0, 1.0)
    v = dq[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(n, dq[..., :1])
    return np.where(n > 1e-12, v / np.maximum(n, 1e-12) * angle, 0.0) * fps / 2.0


def vel_residuals(clip):
    fps = float(np.asarray(clip["fps"]).reshape(-1)[0])
    lin = (clip["body_pos_w"][2:].astype(np.float64) - clip["body_pos_w"][:-2]) * fps / 2.0
    ang = ang_vel_fd(clip["body_quat_w"], fps)
    jv = (clip["joint_pos"][2:].astype(np.float64) - clip["joint_pos"][:-2]) * fps / 2.0
    return (np.median(np.linalg.norm(lin - clip["body_lin_vel_w"][1:-1], axis=-1)),
            np.median(np.linalg.norm(ang - clip["body_ang_vel_w"][1:-1], axis=-1)),
            np.median(np.abs(jv - clip["joint_vel"][1:-1])),
            np.median(np.linalg.norm(clip["body_ang_vel_w"][1:-1], axis=-1)))


def check_velocities(clips):
    print("\n[2] velocities = time derivatives of the poses (median residual over frames and bodies, worst clip)")
    rows = {"original": [], "mirrored": [], "mirrored, angular velocity with the other sign": []}
    for clip in clips:
        m = md.mirror_clip(clip)
        rows["original"].append(vel_residuals(clip))
        rows["mirrored"].append(vel_residuals(m))
        wrong = dict(m)
        wrong["body_ang_vel_w"] = -m["body_ang_vel_w"]
        rows["mirrored, angular velocity with the other sign"].append(vel_residuals(wrong))
    for name, r in rows.items():
        r = np.array(r).max(axis=0)
        print(f"  {name:48s} lin {r[0]:.4f} m/s  ang {r[1]:.4f} rad/s  joint {r[2]:.4f} rad/s  (|w| median {r[3]:.3f})")
    o, m, w = (np.array(rows[k]).max(axis=0) for k in rows)
    ok = m[0] <= 1.01 * o[0] + 1e-6 and m[1] <= 1.01 * o[1] + 1e-6 and m[2] <= 1.01 * o[2] + 1e-6 and w[1] > 2 * m[1]
    verdict("2 velocities", ok, f"mirrored residuals equal the original ones (ang {m[1]:.4f} vs {o[1]:.4f} rad/s); "
            f"the wrong angular-velocity sign gives {w[1]:.4f} rad/s")


# ── 3. forward kinematics on a G1 MJCF ─────────────────────────────────────────────────────────────────────────────
def check_fk(clips, names, mjcf: str, frames_per_clip: int):
    print(f"\n[3] forward kinematics on {mjcf}")
    import mujoco

    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1 and model.jnt_bodyid[free[0]] == model.body("pelvis").id, "expected one free joint (pelvis)"
    root_adr = model.jnt_qposadr[free[0]]
    qadr = [model.jnt_qposadr[model.joint(n).id] for n in md.G1_JOINT_NAMES]
    bid = [model.body(n).id for n in md.G1_BODY_NAMES]

    # 3a: the sign rule against the model: axis x or z -> -1, y -> +1; partners share the axis; ranges mirror
    print("  joint axes and ranges of the model:")
    sign_ok = True
    for i, n in enumerate(md.G1_JOINT_NAMES):
        jid = model.joint(n).id
        axis = model.jnt_axis[jid]
        k = int(np.argmax(np.abs(axis)))
        expected = 1.0 if k == 1 else -1.0
        p = md.G1_JOINT_MIRROR_INDEX[i]
        pid = model.joint(md.G1_JOINT_NAMES[p]).id
        lo, hi = model.jnt_range[jid]
        plo, phi = model.jnt_range[pid]
        s = md.G1_JOINT_MIRROR_SIGN[i]
        mirrored_range = sorted([s * lo, s * hi])
        range_err = max(abs(mirrored_range[0] - plo), abs(mirrored_range[1] - phi))
        good = (abs(abs(axis[k]) - 1.0) < 1e-9 and np.allclose(model.jnt_axis[pid], axis) and expected == s
                and range_err < 1e-3)
        sign_ok &= good
        if not good or i < 3 or "wrist_roll" in n or "knee" in n or "elbow" in n:
            print(f"    {n:28s} axis {'xyz'[k]}  sign {s:+.0f} (from axis {expected:+.0f})  partner "
                  f"{md.G1_JOINT_NAMES[p]:28s} range {lo:+.3f}..{hi:+.3f} -> partner {plo:+.3f}..{phi:+.3f}"
                  + ("" if good else "   <-- MISMATCH"))
    # zero pose, pelvis at the origin: partner link frames must be mirror images in y (pos y -> -y, quat (w,-x,y,-z))
    data.qpos[:] = 0.0
    data.qpos[root_adr + 3] = 1.0
    mujoco.mj_kinematics(model, data)
    frame_err = 0.0
    for b, p in zip(bid, [bid[j] for j in md.G1_BODY_MIRROR_INDEX]):
        frame_err = max(frame_err, float(np.max(np.abs(data.xpos[p] - data.xpos[b] * [1, -1, 1]))),
                        float(quat_angle(data.xquat[p], data.xquat[b] * [1, -1, 1, -1])))
    print(f"  link frames of partners at the zero pose: largest deviation from mirror images {frame_err:.2e}")
    verdict("3a sign rule vs model", sign_ok and frame_err < 1e-4,
            "every joint's sign follows its axis (roll/yaw -1, pitch/knee/elbow +1), partners share axes, "
            "ranges mirror, link frames mirror" if sign_ok else "see MISMATCH lines")

    def fk_errors(clip, frames):
        pos_err, rot_err = np.zeros(len(md.G1_BODY_NAMES)), np.zeros(len(md.G1_BODY_NAMES))
        for t in frames:
            data.qpos[root_adr : root_adr + 3] = clip["body_pos_w"][t, 0]
            data.qpos[root_adr + 3 : root_adr + 7] = clip["body_quat_w"][t, 0]
            data.qpos[qadr] = clip["joint_pos"][t]
            mujoco.mj_kinematics(model, data)
            pos_err = np.maximum(pos_err, np.linalg.norm(data.xpos[bid] - clip["body_pos_w"][t], axis=-1))
            rot_err = np.maximum(rot_err, quat_angle(data.xquat[bid], clip["body_quat_w"][t]))
        return pos_err, rot_err

    def conjugation_variant(clip):
        """Wrong convention for the negative control: orientation M_w R M_w (and its angular velocity rule)."""
        m = md.mirror_clip(clip)
        q = clip["body_quat_w"][:, md.G1_BODY_MIRROR_INDEX]
        m["body_quat_w"] = q * np.array([1, 1, -1, -1], dtype=q.dtype) if md.MIRROR_AXIS == 0 else q * [1, -1, 1, -1]
        return m

    def no_joint_signs(clip):
        m = md.mirror_clip(clip)
        m["joint_pos"] = clip["joint_pos"][:, md.G1_JOINT_MIRROR_INDEX]
        return m

    variants = {
        "original": lambda c: c,
        "mirrored": md.mirror_clip,
        "mirrored across y = 0 instead (axis 1)": lambda c: md.mirror_clip(c, axis=1),
        "wrong: orientation M_w R M_w": conjugation_variant,
        "wrong: joints swapped, no sign flips": no_joint_signs,
    }
    worst = {}
    for label, fn in variants.items():
        pos, rot, per_clip = np.zeros(len(md.G1_BODY_NAMES)), np.zeros(len(md.G1_BODY_NAMES)), []
        for clip in clips:
            frames = np.linspace(0, clip["joint_pos"].shape[0] - 1, frames_per_clip).round().astype(int)
            p, r = fk_errors(fn(clip), frames)
            pos, rot = np.maximum(pos, p), np.maximum(rot, r)
            per_clip.append(p.max())
        worst[label] = (pos, rot)
        i, j = int(np.argmax(pos)), int(np.argmax(rot))
        print(f"  {label:42s} max position error {pos.max() * 1000:8.2f} mm ({md.G1_BODY_NAMES[i]}), "
              f"max orientation error {np.degrees(rot.max()):7.3f} deg ({md.G1_BODY_NAMES[j]})")
    o_pos, o_rot = worst["original"]
    m_pos, m_rot = worst["mirrored"]
    y_pos, y_rot = worst["mirrored across y = 0 instead (axis 1)"]
    # the model is not the asset (link offsets may differ by millimetres), so the mirrored clips must match it as well
    # as the originals do, body by body (left original vs right mirrored: compare the per-body maxima of the partners)
    m_pos_partner = m_pos[md.G1_BODY_MIRROR_INDEX]
    m_rot_partner = m_rot[md.G1_BODY_MIRROR_INDEX]
    print("  per body (original | mirrored partner), worst over the sampled frames:")
    for b in range(len(md.G1_BODY_NAMES)):
        if b in (0, 9, 18, 19, 22, 23, 28, 29):
            print(f"    {md.G1_BODY_NAMES[b]:26s} {o_pos[b] * 1000:7.2f} | {m_pos_partner[b] * 1000:7.2f} mm   "
                  f"{np.degrees(o_rot[b]):6.3f} | {np.degrees(m_rot_partner[b]):6.3f} deg")
    tol_pos = max(2e-3, 2 * o_pos.max())
    tol_rot = max(np.radians(0.5), 2 * o_rot.max())
    ok = (m_pos.max() < tol_pos and m_rot.max() < tol_rot and y_pos.max() < tol_pos and y_rot.max() < tol_rot
          and worst["wrong: orientation M_w R M_w"][1].max() > 10 * tol_rot
          and worst["wrong: joints swapped, no sign flips"][0].max() > 10 * tol_pos)
    verdict("3b forward kinematics", ok,
            f"mirrored {m_pos.max() * 1000:.2f} mm / {np.degrees(m_rot.max()):.3f} deg vs original "
            f"{o_pos.max() * 1000:.2f} mm / {np.degrees(o_rot.max()):.3f} deg; wrong conventions "
            f"{np.degrees(worst['wrong: orientation M_w R M_w'][1].max()):.0f} deg and "
            f"{worst['wrong: joints swapped, no sign flips'][0].max() * 1000:.0f} mm")


# ── 4. catch data ──────────────────────────────────────────────────────────────────────────────────────────────────
def unified_catch_data(module, files, ball_dir, **kwargs):
    return module.catch_data(files, ball_dir, lift=module.TEMP_CLIP_LIFT, aim_at_palms=module.HOLD_ABOVE_PALMS,
                             hold_settle_s=CATCH_SETTLE_S, **kwargs)


def check_catch_data(files, ball_dir, show: int):
    print("\n[4] catch data of the mirrored clips (Unified arguments: lift, aim_at_palms, hold_settle_s 0.3)")
    recorded = [f for f in files if md.ball_file_for(f, ball_dir)]
    n = len(recorded)
    both = unified_catch_data(md, recorded + recorded, ball_dir, mirrored=[False] * n + [True] * n)
    plain, mirr = both[:n], both[n:]
    infos = md.catch_infos(recorded, ball_dir, md.G1_JOINT_NAMES, md.G1_HAND_BODY_INDEXES,
                           hold_settle_s=CATCH_SETTLE_S)
    valid = [i for i in range(n) if plain[i]["valid"]]
    print(f"  {n} clips with a recording, {len(valid)} valid; validity and reasons of the mirrored entries "
          f"{'equal' if all(plain[i]['valid'] == mirr[i]['valid'] and plain[i]['reason'] == mirr[i]['reason'] for i in range(n)) else 'DIFFER'}")

    # the mirrored entries against the points computed from the mirrored clip itself
    err_hold = err_catch = 0.0
    times_equal = True
    for i in valid:
        clip = load(recorded[i])
        m = md.mirror_clip(clip)
        fps = float(clip["fps"].reshape(-1)[0])
        frames = clip["joint_pos"].shape[0]
        catch_frame = int(round(infos[i]["catch_time"] * fps))
        hold_frame = min(frames - 1, catch_frame + int(round(CATCH_SETTLE_S * fps)))
        hold = md.hold_point_b(m, hold_frame, md.G1_HAND_BODY_INDEXES)
        catch = md.palm_midpoint(m, catch_frame, md.G1_HAND_BODY_INDEXES) + [0, 0, md.TEMP_CLIP_LIFT + md.HOLD_ABOVE_PALMS]
        err_hold = max(err_hold, float(np.max(np.abs(np.subtract(hold, mirr[i]["hold_point"])))))
        err_catch = max(err_catch, float(np.max(np.abs(catch - mirr[i]["catch_point"]))))
        times_equal &= mirr[i]["catch_time"] == plain[i]["catch_time"] and mirr[i]["flight_time"] == plain[i]["flight_time"]
    verdict("4a catch data vs mirrored clip", err_hold < 1e-5 and err_catch < 1e-5 and times_equal,
            f"hold point {err_hold:.1e} m, catch point {err_catch:.1e} m from the points of the mirrored clip; "
            f"catch and flight times {'unchanged' if times_equal else 'CHANGED'}")

    def rel_pelvis(point, clip, t):
        """A clip-frame point relative to the pelvis in its yaw frame (as the hold point)."""
        pelvis = clip["body_pos_w"][t, 0] + [0, 0, md.TEMP_CLIP_LIFT]
        return md._rot_z(np.asarray(point) - pelvis, -md._yaw_wxyz(clip["body_quat_w"][t, 0]))

    print(f"  first {show} valid clips (m; catch point in the clip frame and relative to the pelvis in its yaw frame):")
    for i in valid[:show]:
        clip = load(recorded[i])
        m = md.mirror_clip(clip)
        t = int(round(infos[i]["catch_time"] * float(clip["fps"].reshape(-1)[0])))
        name = os.path.basename(recorded[i])
        for label, d, c in (("orig", plain[i], clip), ("mirr", mirr[i], m)):
            print(f"    {name:24s} {label}  hold {np.round(d['hold_point'], 3)}  catch {np.round(d['catch_point'], 3)}"
                  f"  catch rel. pelvis {np.round(rel_pelvis(d['catch_point'], c, t), 3)}")
    hy = np.array([plain[i]["hold_point"][1] for i in valid])
    hy_m = np.array([mirr[i]["hold_point"][1] for i in valid])
    both_y = np.concatenate([hy, hy_m])
    print(f"  mean lateral hold point: {hy.mean() * 100:+.2f} cm over the {len(hy)} clips (median {np.median(hy) * 100:+.2f}), "
          f"{both_y.mean() * 100:+.2f} cm with the mirrored copies ({len(both_y)} entries)")
    flips = all(np.isclose(mirr[i]["hold_point"][1], -plain[i]["hold_point"][1]) and
                np.allclose([mirr[i]["hold_point"][0], mirr[i]["hold_point"][2]],
                            [plain[i]["hold_point"][0], plain[i]["hold_point"][2]]) for i in valid)
    verdict("4b hold point sides", flips and abs(both_y.mean()) < 1e-9,
            f"hold y flips, x and z stay; mean y {hy.mean() * 100:+.2f} -> {both_y.mean() * 100:+.2f} cm")
    return recorded, plain


# ── 5. switch off: identical to the committed version ──────────────────────────────────────────────────────────────
def git_show(rel: str) -> str:
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO, check=True, capture_output=True, text=True).stdout


def check_switch_off(files, ball_dir, recorded):
    print("\n[5] switch off: identical to the committed version (git show HEAD)")
    tmp = Path(tempfile.mkdtemp(prefix="check_mirror_"))
    old_bc = tmp / "a" / "b" / "c" / "d" / "bc_old"  # motion_data.REPO_ROOT looks five levels up
    (old_bc / "mdp" / "commands").mkdir(parents=True)
    (old_bc / "motion_data.py").write_text(git_show(f"{BC_REL}/motion_data.py"))
    (old_bc / "rubber_hand.py").write_text(git_show(f"{BC_REL}/rubber_hand.py"))
    (old_bc / "mdp" / "commands" / "motion_command.py").write_text(git_show(f"{BC_REL}/mdp/commands/motion_command.py"))
    old_md = load_module("motion_data_head", old_bc / "motion_data.py")

    old = unified_catch_data(old_md, recorded, ball_dir)
    new = unified_catch_data(md, recorded, ball_dir)
    new_flags = unified_catch_data(md, recorded, ball_dir, mirrored=[False] * len(recorded))
    verdict("5a catch_data off", old == new == new_flags,
            f"catch_data of {len(recorded)} clips equal to HEAD (mirrored=None and all False)")

    try:
        import torch
    except ImportError:
        results["5b MotionLoader off"] = "NOT RUN (no torch)"
        print("  MotionLoader: NOT RUN (torch not installed)")
        return
    stub_isaaclab()
    for pkg, root in (("bc_new", BC), ("bc_old", old_bc)):
        for sub in ("", ".mdp", ".mdp.commands"):
            module = types.ModuleType(pkg + sub)
            module.__path__ = [str(root / sub.replace(".", "/").lstrip("/"))]
            sys.modules[pkg + sub] = module
    sys.modules["bc_new.motion_data"] = md
    new_mc = load_module("bc_new.mdp.commands.motion_command", BC / "mdp" / "commands" / "motion_command.py",
                         "bc_new.mdp.commands")
    old_mc = load_module("bc_old.mdp.commands.motion_command", old_bc / "mdp" / "commands" / "motion_command.py",
                         "bc_old.mdp.commands")

    # Unified's settings: tracked bodies, lead-in, cut after the catch, end hold, lift
    data = [d for d in unified_catch_data(md, recorded, ball_dir)]
    clips = [f for f, d in zip(recorded, data) if d["valid"]]
    hold_from = [d["catch_time"] + CATCH_SETTLE_S for d in data if d["valid"]]
    bodies = [md.G1_BODY_NAMES.index(n) for n in UNIFIED_BODY_NAMES]
    kw = dict(start_hold_s=6.0, end_hold_s=5.0, lift=md.TEMP_CLIP_LIFT)
    tensors = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
               "time_step_total")

    def same(a, b):
        return all(torch.equal(getattr(a, k), getattr(b, k)) for k in tensors) and a.fps == b.fps

    ref = old_mc.MotionLoader(clips, bodies, hold_from_s=hold_from, **kw)
    off_none = new_mc.MotionLoader(clips, bodies, hold_from_s=hold_from, **kw)
    off_false = new_mc.MotionLoader(clips, bodies, hold_from_s=hold_from, mirrored=[False] * len(clips), **kw)
    verdict("5b MotionLoader off", same(ref, off_none) and same(ref, off_false),
            f"all tensors of {len(clips)} clips bit-identical to HEAD (mirrored=None and all False)")

    # mirrored at load time == the committed loader fed with mirrored clip files (body selection, lift, hold cycle)
    mirror_dir = tmp / "mirrored"
    mirror_dir.mkdir()
    mirrored_files = []
    for f in clips:
        out = mirror_dir / os.path.basename(f)
        np.savez(out, **md.mirror_clip(load(f)))
        mirrored_files.append(str(out))
    both = new_mc.MotionLoader(clips + clips, bodies, hold_from_s=hold_from + hold_from,
                               mirrored=[False] * len(clips) + [True] * len(clips), **kw)
    ref_m = old_mc.MotionLoader(clips + mirrored_files, bodies, hold_from_s=hold_from + hold_from, **kw)
    verdict("5c MotionLoader mirrored", same(both, ref_m),
            f"{2 * len(clips)} clips (plain + mirrored) bit-identical to HEAD's loader on mirrored files")


def stub_isaaclab():
    """Just enough of Isaac Lab to import motion_command.py (only MotionLoader is used)."""
    class Anything:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return Anything()

        def __getitem__(self, key):
            return Anything()

        def __call__(self, *args, **kwargs):
            return Anything()

        def __setattr__(self, name, value):
            pass

    modules = {
        "isaaclab": {}, "isaaclab.assets": {"Articulation": Anything},
        "isaaclab.managers": {"CommandTerm": Anything, "CommandTermCfg": Anything},
        "isaaclab.markers": {"VisualizationMarkers": Anything, "VisualizationMarkersCfg": Anything},
        "isaaclab.markers.config": {"FRAME_MARKER_CFG": Anything()},
        "isaaclab.utils": {"configclass": lambda c: c},
        "isaaclab.utils.math": {n: Anything() for n in ("quat_apply", "quat_error_magnitude", "quat_from_euler_xyz",
                                                       "quat_inv", "quat_mul", "sample_uniform", "yaw_quat")},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="*", default=None, help="Clips (default: the auto-discovered dataset).")
    parser.add_argument("--ball_dir", default=None, help="Ball recordings (default: from the dataset search).")
    parser.add_argument("--mjcf", default=None, help="G1 29-DoF MJCF for the forward-kinematics check.")
    parser.add_argument("--frames_per_clip", type=int, default=12)
    parser.add_argument("--show", type=int, default=5, help="Clips printed in the catch-data table.")
    parser.add_argument("--write_mirrored", default=None,
                        help="Write the mirrored clips to this directory (for check_npz_fk.py) and stop.")
    args = parser.parse_args()

    files, ball_dir, source = md.find_motion_data()
    if args.files:
        files = args.files
    ball_dir = args.ball_dir or ball_dir
    assert files, "no clips found"
    print(f"clips: {len(files)} from {source if not args.files else 'the command line'}; ball recordings: {ball_dir}")
    print(f"mirror plane: world axis {md.MIRROR_AXIS} negated")
    if args.write_mirrored:
        os.makedirs(args.write_mirrored, exist_ok=True)
        for f in files:
            np.savez(os.path.join(args.write_mirrored, os.path.basename(f)), **md.mirror_clip(load(f)))
        print(f"wrote {len(files)} mirrored clips to {args.write_mirrored}")
        return

    print("pairs (joint: partner, sign):")
    for i, n in enumerate(md.G1_JOINT_NAMES):
        print(f"  {i:2d} {n:28s} -> {md.G1_JOINT_NAMES[md.G1_JOINT_MIRROR_INDEX[i]]:28s} {md.G1_JOINT_MIRROR_SIGN[i]:+.0f}")
    print("pairs (body: partner):")
    for i, n in enumerate(md.G1_BODY_NAMES):
        print(f"  {i:2d} {n:28s} -> {md.G1_BODY_NAMES[md.G1_BODY_MIRROR_INDEX[i]]}")

    clips = [load(f) for f in files]
    check_involution(clips)
    check_velocities(clips)
    if args.mjcf:
        try:
            check_fk(clips, files, os.path.expanduser(args.mjcf), args.frames_per_clip)
        except ImportError:
            results["3 forward kinematics"] = "NOT RUN (no mujoco)"
    else:
        results["3 forward kinematics"] = "NOT RUN (no --mjcf)"
    if ball_dir:
        recorded, _ = check_catch_data(files, ball_dir, args.show)
        check_switch_off(files, ball_dir, recorded)
    else:
        results["4/5 catch data"] = "NOT RUN (no ball recordings)"

    print("\nRESULT:")
    for name, text in results.items():
        print(f"  {name:32s} {text}")
    print("  (the asset itself: --write_mirrored <dir>, then check_npz_fk.py --headless --files <dir>/*.npz)")


if __name__ == "__main__":
    main()
