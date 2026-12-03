"""Check the actuator dynamics of a task in Isaac (K11 of the Unified-7 plan): the delay of the joint targets and the
gain factor per robot, and that the critic's privileged slots carry both.

Random actions, no policy. After every control step the target that the drives hold must be the one of the control
step before for a robot whose delay is a whole control step, and the new one for every shorter delay (the new target
then arrived within the step). The gains in PhysX must be the nominal ones times the robot's factor.

    python scripts/rsl_rl/check_actuator_dynamics.py --headless --num_envs 64 --steps 200
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="Unitree-G1-29dof-BallCatch-Unified7")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import os  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402,F401
import unitree_rl_lab.tasks.ball_catching.mdp as mdp  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=cfg)
    env.reset()
    ue = env.unwrapped
    robot = ue.scene["robot"]
    term = ue.action_manager.get_term(ue.action_manager.active_terms[0])
    decimation = int(cfg.decimation)
    low, high = term.cfg.delay_steps_range
    print(f"[actuators] {args_cli.task}: delay {low}-{high} physics steps of {1000 * ue.physics_dt:.1f} ms, decimation "
          f"{decimation}", flush=True)

    counts = torch.zeros(high + 1, dtype=torch.long)
    wrong_late = wrong_now = checked_late = checked_now = 0
    previous = None
    for _ in range(args_cli.steps):
        delay = term.delay_steps.clone()  # as drawn for the episodes that are running in this step
        fresh = term._fresh.clone() if high > 0 else torch.zeros_like(delay, dtype=torch.bool)  # only kept with a delay
        actions = 0.3 * torch.randn(ue.num_envs, ue.action_manager.total_action_dim, device=ue.device)
        env.step(actions)
        reset = ue.episode_length_buf == 0
        target = robot.data.joint_pos_target
        now = term.processed_actions
        if previous is not None:
            valid = ~reset & ~fresh
            whole = valid & (delay >= decimation)
            partial = valid & (delay < decimation)
            wrong_late += int(((target - previous).abs().amax(dim=1) > 1e-5)[whole].sum())
            wrong_now += int(((target - now).abs().amax(dim=1) > 1e-5)[partial].sum())
            checked_late += int(whole.sum())
            checked_now += int(partial.sum())
        counts += torch.bincount(delay.cpu(), minlength=high + 1)[: high + 1]
        previous = now.clone()
    print(f"  delay drawn per robot and step: {dict(enumerate((counts / counts.sum()).round(decimals=3).tolist()))}")
    print(f"  delay of a whole control step: target of the step before held in {checked_late - wrong_late} of {checked_late} "
          f"robot steps; shorter delay: the new target held in {checked_now - wrong_now} of {checked_now}")

    scale = getattr(ue, "_actuator_gain_scale", None)
    stiffness = robot.data.joint_stiffness / robot.data.default_joint_stiffness
    damping = robot.data.joint_damping / robot.data.default_joint_damping
    physx = robot.root_physx_view.get_dof_stiffnesses().to(ue.device) / robot.data.default_joint_stiffness
    if scale is None:
        print("  gains: not randomized")
    else:
        spread = max(float((stiffness - scale.unsqueeze(1)).abs().max()), float((damping - scale.unsqueeze(1)).abs().max()))
        print(f"  gain factor per robot {float(scale.min()):.3f}-{float(scale.max()):.3f}; stiffness and damping of all "
              f"joints off it by at most {spread:.1e}; PhysX drive stiffness off it by at most "
              f"{float((physx - scale.unsqueeze(1)).abs().max()):.1e}")
    slots = mdp.privileged_params(ue)
    expected_delay = term.delay_steps.float() / (0.5 * high) - 1.0 if high > 0 else torch.zeros(ue.num_envs, device=ue.device)
    expected_gain = (scale - 1.0) / 0.2 if scale is not None else torch.zeros(ue.num_envs, device=ue.device)
    print(f"  critic slots: delay off by at most {float((slots[:, 8] - expected_delay).abs().max()):.1e}, gain factor by "
          f"{float((slots[:, 9] - expected_gain).abs().max()):.1e}; slots 10-11 zero: {bool((slots[:, 10:] == 0).all())}")
    # a task without a delay has no robot step with a whole step of it
    ok = wrong_late == 0 and wrong_now == 0 and checked_now > 0 and (checked_late > 0 or high < decimation)
    print("RESULT:", "OK" if ok else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # Kit's shutdown can hang
