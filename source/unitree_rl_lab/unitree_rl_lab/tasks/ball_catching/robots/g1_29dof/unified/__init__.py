import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-BallCatch-Unified",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_catch_env_cfg:RobotEnvCfgUnified",
        "play_env_cfg_entry_point": f"{__name__}.ball_catch_env_cfg:RobotPlayEnvCfgUnified",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.ball_catching.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# the seventh run as the Unified-7 plan builds it: the Unified config with the plan's work packages switched on
# (unified7_env_cfg.py); "...-Unified" stays the configuration the pilot of 2026-11-24 trained
gym.register(
    id="Unitree-G1-29dof-BallCatch-Unified7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.unified7_env_cfg:Unified7EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.unified7_env_cfg:Unified7PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.ball_catching.agents.rsl_rl_ppo_cfg:Unified7PPORunnerCfg",
    },
)
