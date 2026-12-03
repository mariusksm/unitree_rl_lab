# Sim2Sim (MuJoCo)

Runs a policy trained in Isaac Lab unchanged in MuJoCo: the exported ONNX policy, the same robot, the same control loop (policy at 50 Hz, PD control on 5 ms physics steps) and the same actor observations, computed from the run's `params/deploy.yaml` and `params/env.yaml`. Only the physics engine changes, so a policy that leans on PhysX quirks shows up here before the real robot. Status and plan: spec Section 11 (item 9).

## Setup (group workstations)

```bash
bash sim2sim/setup.sh
```

- **Python environment** `~/envs/sim2sim`: system Python 3.10 with the locked packages of `requirements.txt` (MuJoCo 3.10.0 as in the shared conda env `gmr`, onnxruntime 1.22.0 as in the C++ deploy). uv takes them from the shared cache `/opt/uv-cache`. The shared environments `env_isaaclab` and `gmr` stay untouched.
- **Robot model** `~/unitree_mjcf/g1`: the G1 (29 DoF) MJCF and meshes of [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) at a pinned commit (Apache-2.0, `LICENCE` and `SOURCE` are copied along). `g1.xml` is the model mjlab trains with (collision capsules), `scene_g1.xml` Unitree's model for their C++ simulator (collision meshes, torque motors). Override the location with `UNITREE_MJCF_DIR`.
- **Check** `tools/check_env.py`: versions, both models load, a 1-s passive simulation. Its state hash is the same on both workstations (checked 2026-10-29 on W1 and W2), so results are comparable between them. `--render frame.png` tests headless rendering (EGL).

Change a package: edit `requirements.in`, lock again with the command at its top, run `setup.sh` on both workstations.

## Running a policy

```bash
# Isaac Lab environment (torch + onnx only): actor of a checkpoint -> policy.onnx (+ policy_check.npz)
python sim2sim/tools/export_onnx.py /abs/path/model_3000.pt --out policy
# sim2sim environment: stand 30 s from the default pose (or --start_clip <clip.npz>), with video
~/envs/sim2sim/bin/python sim2sim/run.py --onnx policy.onnx --deploy <run>/params/deploy.yaml --isaac isaac_g1.json \
    --seconds 30 --video stand.mp4
```

`run.py` builds the G1 with the Isaac collision shapes (`model.py`), the armature, drive gains and effort limits of the Isaac asset (position actuators, implicitfast integrator, 5 ms step) and runs the policy every 20 ms on the actor observation of the run's `deploy.yaml` (term order, scales, 5-frame history). So far there is no ball: the ball terms say "not visible". Default pose, gains, limits and action scale are taken exactly from the dump; `deploy.yaml` rounds them to three digits.

## Throws

```bash
~/envs/sim2sim/bin/python sim2sim/run.py --onnx policy.onnx --run <run dir> --isaac isaac_g1.json --throws 200 \
    [--easy] [--ball_dampratio 0.7] [--video throws.mp4 --video_throws 6]
```

Episodes as in the Advanced tasks (formerly Phase 2): throw sampled from `commands.ball_throw` of the run's `env.yaml` (`ball.Throw`), parked until the wait (`--wait`, log-uniform 0.5–8 s) is over, launched with the drag-compensated velocity, air drag every control step, VICON model, catch check (`ball.CatchState`) and the Phase 2 terminations. MuJoCo's contacts spring at every speed while PhysX's restitution only acts above its bounce threshold; with a damping ratio that matches Isaac's free bounce (0.4) a ball wedged between forearms and belly is shot out, so the default is 0.7 (drop bounce e = 0.14, `--drop_test`). 2026-10-29 with `model_4500.pt` of the third Unified run: 23 % caught (Isaac 44 %).

**A ball that bounces needs a 1 ms physics step** (pilot of 2026-12-02, `analysis/2026-12-02_pilot1_mujoco/` outside the repository). At the default 5 ms no ball with a plausible contact time is integrated cleanly: the default ball's bounce scatters between 0.07 and 0.54 with the moment of the impact, and the damping ratio 0.4 used on 2026-10-29 gains energy in 21 of 48 impacts, so the 44–54 % caught with it were an artefact of the step. Since then:

```bash
# the measured ball (restitution 0.6 at 4.5 m/s): explicit spring and damper, 1 ms step; check a setting first
~/envs/sim2sim/bin/python sim2sim/run.py ... --physics_dt 0.001 --ball_stiffness 10000 --ball_damping 11.7 --drop_test
~/envs/sim2sim/bin/python sim2sim/run.py ... --physics_dt 0.001 --ball_stiffness 10000 --ball_damping 11.7 --throws 1000 \
    --seed_per_throw --threads 1 --out throws.json [--action_delay_ms 20] [--gain_scale 0.8] [--first_throw 250]
```

- `--physics_dt` (must divide 20 ms; the policy stays at 50 Hz), `--ball_timeconst`, `--ball_stiffness` / `--ball_damping` (N/m and N·s/m against a fixed surface: the stiffness sets the contact time, the damping the bounce; 25.7 / 11.7 / 7.9 N·s/m give a bounce of 0.34 / 0.6 / 0.69 at 10 000 N/m). `--drop_test` reports the bounce at 0.5–5 m/s at the step and at half the step, the contact time and any energy gain.
- `--action_delay_ms` (the joint targets reach the actuators that much later, rounded to physics steps) and `--gain_scale` (stiffness and damping of all joints).
- `--seed_per_throw` seeds every throw on its own, so that two settings see the same throws (with one random stream they differ from the second throw on); `--first_throw` splits a list over processes, `--out` writes per-throw records, `--threads 1` keeps a run on one core.
- Result with the final actors of Advanced-E and -S on 1000 paired throws: 97.5 / 97.0 % caught with the default ball, 84.0 / 82.7 % with a bounce of 0.6, 62.4 / 65.5 % with 0.7; E with 0.6 and 20 ms delay 46.9 %, with gains × 0.8 75.7 %.

## Ball observations

`ball.py` is the numpy port of the VICON model of `BallCommand` (detection delay, latency, per-throw bias, noise, dropout bursts, occlusion in the catch box, ballistic coasting) and of the actor terms `ball_state`, `ball_visible` and `ball_intercept`; its parameters are those of `commands.ball_throw` in the run's `params/env.yaml`. `tools/record_ball_obs.py` (Isaac) records the true states and the actor's ball terms with a deterministic VICON model, `tools/check_ball_obs.py` replays the states through the port and compares:

```bash
python sim2sim/tools/record_ball_obs.py --headless --num_envs 16 --steps 1000 --out ball_obs.npz   # also --wide_zone
~/envs/sim2sim/bin/python sim2sim/tools/check_ball_obs.py ball_obs.npz
```

## Model comparison

`tools/dump_isaac_model.py` (Isaac Lab environment) writes the G1 as PhysX simulates it to JSON, `tools/compare_models.py` (sim2sim environment) compares it with MJCF files: masses, centres of mass, inertia, forward kinematics, collision shapes, joint ranges, armature and effort limits.

```bash
# Isaac Lab environment
python sim2sim/tools/dump_isaac_model.py --headless --device cpu --out isaac_g1.json
# sim2sim environment
~/envs/sim2sim/bin/python sim2sim/tools/compare_models.py isaac_g1.json ~/unitree_mjcf/g1/g1.xml ~/unitree_mjcf/g1/scene_g1.xml
```

## MuJoCo model with the Isaac collision shapes

`model.py` builds the G1 from `g1.xml` and replaces its collision capsules with the shapes of the Isaac asset, read from the dump: the same meshes (they match the USD meshes in the body frame) as convex hulls of at most 64 vertices like PhysX, and the same primitives at the same poses. A dump made with `--ball_asset` gives the robot of the ball tasks (`tasks/ball_catching/robot_assets.py`): solid forearms (spec pitfall 26) and the rubber hands split into convex parts, which `model.py` cuts from the MJCF's rubber hand mesh with the same rule (`rubber_hand.part_masks`).

- `tools/check_self_collision.py`: overlaps between the robot's own collision shapes over all frames of the reference clips (kinematic, no simulation), e.g. `--focus elbow,wrist_pitch` for the forearm colliders.
- `tools/probe_arm_contacts.py` (Isaac) and `tools/analyze_arm_contacts.py` (sim2sim environment): the ball of the tasks dropped onto forearm, wrist and hand at 0.6–6.5 m/s, and how deep it gets into the real arm surface (the visual meshes).

```bash
python sim2sim/tools/dump_isaac_model.py --headless --device cpu --ball_asset --out isaac_g1_ball.json
~/envs/sim2sim/bin/python sim2sim/tools/check_self_collision.py isaac_g1_forearm.json ~/unitree_mjcf/g1 ~/imitation-data/isaaclab/g1 --stride 2
python sim2sim/tools/probe_arm_contacts.py --headless --ball_asset --out probe.npz
~/envs/sim2sim/bin/python sim2sim/tools/analyze_arm_contacts.py probe.npz ~/unitree_mjcf/g1
```
