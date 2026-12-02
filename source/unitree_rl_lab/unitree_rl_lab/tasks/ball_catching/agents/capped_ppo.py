"""PPO for a run from scratch with a bound on the action noise (K7 of the Unified-7 plan, outside the repository:
H-ReACT/analysis/2026-11-24_unified7_plan_v2/)."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


def _at(points: list[tuple[int, float]] | None, iteration: int) -> float | None:
    """Value of a schedule given as (iteration, value) points: nothing before the first point, linear between two
    points, the last value from the last point on."""
    if not points:
        return None
    points = sorted((int(i), float(v)) for i, v in points)
    if iteration < points[0][0]:
        return None
    for (i0, v0), (i1, v1) in zip(points, points[1:]):
        if iteration < i1:
            return v0 + (v1 - v0) * (iteration - i0) / max(i1 - i0, 1)
    return points[-1][1]


class CappedPPO(PPO):
    """Plain PPO with two schedules over the updates (= iterations), both off by default:

    - ``std_cap``: an upper bound on the action std, applied after every update, as (iteration, bound) points. The
      third Unified run collapsed twice when the std had drifted up to 0.8 (catches 56 % -> 0 %, spec pitfall 29); the
      entropy bonus was lowered since, and a bound of 0.6 from iteration 2000 on (the sixth run stood at 0.34 there,
      down from its start at 1.0) keeps it from drifting back. A falling bound at the end of a run (0.6 -> 0.25) is the
      plan's phase with little action noise: the deterministic policy caught 90 % where the noisy one caught 79 %
      (pitfall 35), so the last iterations should train what is deployed.
    - ``entropy_schedule``: the entropy coefficient as (iteration, value) points; before the first point it is
      ``entropy_coef``.

    The bound existed only in ``AnchoredPPO``, which also rebuilds the optimizer with two parameter groups and replaces
    the adaptive learning-rate schedule, both made for fine-tuning a loaded actor. This class changes nothing else
    about PPO: without the two schedules its updates are those of ``PPO``. The update counter is saved with every
    checkpoint, so a resumed run continues its schedules.
    """

    def __init__(
        self,
        *args,
        std_cap: list[tuple[int, float]] | None = None,
        entropy_schedule: list[tuple[int, float]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.std_cap = std_cap
        self.entropy_schedule = entropy_schedule
        self.updates_done = 0  # restored on a full resume

    def update(self) -> dict[str, float]:
        entropy_coef = _at(self.entropy_schedule, self.updates_done)
        if entropy_coef is not None:
            self.entropy_coef = entropy_coef
        loss_dict = super().update()
        self.updates_done += 1
        cap = _at(self.std_cap, self.updates_done)
        if cap is not None:
            self._cap_std(cap)
            loss_dict["std_cap"] = cap
        return loss_dict

    def _cap_std(self, cap: float) -> None:
        distribution = self.actor.distribution
        with torch.no_grad():
            if hasattr(distribution, "std_param"):
                distribution.std_param.clamp_(max=cap)
            elif hasattr(distribution, "log_std_param"):
                distribution.log_std_param.clamp_(max=float(torch.log(torch.tensor(cap))))
            else:  # a bound that silently does nothing would only show after hours
                raise AttributeError(
                    f"CappedPPO: {type(distribution).__name__} has neither std_param nor log_std_param to bound"
                )

    def save(self) -> dict:
        saved = super().save()
        saved["capped_ppo_updates_done"] = self.updates_done
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """As PPO; a full resume (``load_cfg`` None) also restores where the schedules stand (from a checkpoint
        written by plain PPO: its iteration), and the loaded std is capped before the first rollout."""
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None:
            self.updates_done = int(loaded_dict.get("capped_ppo_updates_done", loaded_dict.get("iter", 0)))
        cap = _at(self.std_cap, self.updates_done)
        if cap is not None:
            self._cap_std(cap)
        return load_iteration
