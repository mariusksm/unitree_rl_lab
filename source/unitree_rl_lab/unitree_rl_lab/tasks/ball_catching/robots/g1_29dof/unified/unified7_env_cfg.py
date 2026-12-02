"""The seventh Unified run as the Unified-7 plan builds it (H-ReACT/analysis/2026-11-24_unified7_plan_v2/, outside
the repository): the Unified config with the plan's work packages switched on.

Every package is a switch that is off in ``RobotEnvCfgUnified`` (task ``...-Unified``: the configuration of chain v2,
which the pilot of 2026-11-24 trained), so each can be checked and switched off on its own. Switched on here so far:

- **K1** observation contract 2 (``obs_contract.py``; spec Section 6.1): the interception point with air drag and only
  for a ball in free flight, the flight flag and the measurement age as actor inputs, five more critic slots, and the
  perception assumed for the live pipeline. It has to be in before the run starts: an actor's input cannot change
  afterwards.
"""

from unitree_rl_lab.tasks.ball_catching.obs_contract import apply_contract_2, critic_v2

from .ball_catch_env_cfg import ObservationsCfg, RobotEnvCfgUnified, RobotPlayEnvCfgUnified

# critic of contract 2 with the reference in its motion slots; kind of episode 0 = with a reference motion
CriticV2Cfg = critic_v2(ObservationsCfg.CriticCfg, kind=0.0, name="CriticV2Cfg", module=__name__)


def apply_unified7(cfg):
    """Switch on the work packages of the plan that are built, on a Unified config (training or play)."""
    apply_contract_2(cfg, CriticV2Cfg)  # K1


class Unified7EnvCfg(RobotEnvCfgUnified):
    """Training config of the seventh Unified run (task ``Unitree-G1-29dof-BallCatch-Unified7``)."""

    def __post_init__(self):
        super().__post_init__()
        apply_unified7(self)


class Unified7PlayEnvCfg(RobotPlayEnvCfgUnified):
    """Evaluated as Unified before (a lost ball ends the episode, nothing reported before the launch; the flags of
    ``eval_catch.py`` change that), with the same packages switched on."""

    def __post_init__(self):
        super().__post_init__()
        apply_unified7(self)
