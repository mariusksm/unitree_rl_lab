"""The Advanced and chain-v2 stages once more with observation contract 2 (``obs_contract.py``; spec Section 6.1).

An actor trained on contract 2 (the seventh Unified run on) cannot run in the stages of the first contract, and the
actors of the first contract (A to S, the pilot) cannot run here. These variants are where a contract-2 actor is
evaluated under deployment conditions and, as the plan's fallback, fine-tuned with the anchor. Each is the stage's own
config with the contract switched on last; its task id is the stage's with ``-Obs2`` appended and its class name the
stage's with ``Obs2`` before ``EnvCfg`` (``V2EEnvCfg`` -> ``V2EObs2EnvCfg``, ``V2EPlayEnvCfg`` -> ``V2EPlayObs2EnvCfg``).
"""

from unitree_rl_lab.tasks.ball_catching.obs_contract import apply_contract_2, critic_v2

from . import ball_catch_env_cfg as first_chain
from . import v2_env_cfg as chain_v2

# critic of contract 2 with zeros in the motion slots; kind of episode 1 = deployment conditions, no reference
CriticV2Cfg = critic_v2(first_chain.ObservationsCfg.CriticCfg, kind=1.0, name="CriticV2Cfg", module=__name__)

STAGES = {"Advanced": ("A", "A2", "B", "C", "D", "E", "S"), "V2": ("A", "C", "D", "E")}


def _with_contract_2(base: type) -> type:
    class Variant(base):
        def __post_init__(self):
            super().__post_init__()
            apply_contract_2(self, CriticV2Cfg)

    Variant.__name__ = Variant.__qualname__ = base.__name__.replace("EnvCfg", "Obs2EnvCfg")
    Variant.__module__ = __name__
    Variant.__doc__ = f"``{base.__name__}`` with observation contract 2."
    return Variant


for _prefix, _stages in STAGES.items():
    _module = first_chain if _prefix == "Advanced" else chain_v2
    for _stage in _stages:
        for _play in ("", "Play"):
            _variant = _with_contract_2(getattr(_module, f"{_prefix}{_stage}{_play}EnvCfg"))
            globals()[_variant.__name__] = _variant
