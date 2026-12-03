from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class ClampedJointPositionAction(JointPositionAction):
    """Joint position targets clamped to the joint limits of the asset.

    With the BeyondMimic action scale the targets are otherwise unbounded: the Phase 2 baseline (2026-10-27) drove the
    ankle-roll targets 2-4 rad past the joint range and stood on the hard stops with saturated torque. Clamping the
    targets to the hard limits removes that lever without shrinking the reachable range (the soft limits would forbid
    straight knees): with the joint and its target on the stop, the PD error and thus the torque is zero.

    The clamp is the ``clip`` of :class:`JointAction` (applied to the processed targets), intersected with the asset's
    hard joint limits at startup. ``export_deploy_cfg`` therefore writes the limits into ``deploy.yaml`` and the C++
    deployment (``JointAction::process_actions``) clamps the same way. ``target_excess`` feeds a penalty: beyond the
    clamp a larger raw action changes nothing, so without it the raw actions (``last_action`` observation) can run off.

    ``delay_steps_range`` (K11 of the Unified-7 plan): a new target reaches the actuators that many physics steps
    late, drawn per robot at every reset; until then the target of the control step before stays. The actor is not
    told: its ``last_action`` is what it commanded. In MuJoCo 20 ms of such a delay cost the final actor of
    Advanced-E, trained without it, 37 points of catch rate, and at 40 ms it fell while standing (pilot of 2026-12-02).
    """

    cfg: ClampedJointPositionActionCfg

    def __init__(self, cfg: ClampedJointPositionActionCfg, env: ManagerBasedEnv):
        if cfg.clip is None:
            raise ValueError("ClampedJointPositionActionCfg.clip must not be None: the joint limits are applied through it")
        super().__init__(cfg, env)
        limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        self._clip = torch.stack(
            [torch.maximum(self._clip[..., 0], limits[..., 0]), torch.minimum(self._clip[..., 1], limits[..., 1])], dim=-1
        )
        self.target_excess = torch.zeros(self.num_envs, device=self.device)
        """Per env: sum over the joints of |unclamped - clamped| target (rad) of the last processed action."""
        low, high = (int(x) for x in cfg.delay_steps_range)
        if not 0 <= low <= high:
            raise ValueError(f"ClampedJointPositionActionCfg.delay_steps_range must be 0 <= low <= high, got {(low, high)}")
        self._delayed = high > 0
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        """Per env: physics steps by which a new target reaches the actuators late (``delay_steps_range``)."""
        self._previous_targets = torch.zeros_like(self._processed_actions)  # of the control step before
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)  # no step since the reset
        self._substep = 0
        if self._delayed:
            self.delay_steps[:] = torch.randint(low, high + 1, (self.num_envs,), device=self.device)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        targets = self._raw_actions * self._scale + self._offset
        clamped = torch.clamp(targets, min=self._clip[..., 0], max=self._clip[..., 1])
        if self._delayed:
            # the first step after a reset has no target before it: the new one applies at once
            self._previous_targets = torch.where(self._fresh.unsqueeze(1), clamped, self._processed_actions)
            self._fresh[:] = False
            self._substep = 0
        self._processed_actions = clamped
        self.target_excess = (targets - self._processed_actions).abs().sum(dim=-1)

    def apply_actions(self):
        if not self._delayed:
            super().apply_actions()
            return
        # called before every physics step: the target of the control step before until the delay is over
        late = (self._substep < self.delay_steps).unsqueeze(1)
        targets = torch.where(late, self._previous_targets, self._processed_actions)
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self._delayed:
            ids = slice(None) if env_ids is None else env_ids
            count = self.num_envs if env_ids is None else len(env_ids)
            low, high = (int(x) for x in self.cfg.delay_steps_range)
            self._fresh[ids] = True
            self.delay_steps[ids] = torch.randint(low, high + 1, (count,), device=self.device)


@configclass
class ClampedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`ClampedJointPositionAction`."""

    class_type: type = ClampedJointPositionAction

    clip: dict[str, tuple] | None = {".*": (-math.inf, math.inf)}
    """Clip range of the targets (dict of regex expressions), intersected with the asset's hard joint limits; the
    default leaves just the joint limits. Must not be ``None`` (``export_deploy_cfg`` exports the clamp only if set)."""

    delay_steps_range: tuple[int, int] = (0, 0)
    """Physics steps (inclusive) by which a new target reaches the actuators late, drawn per robot at every reset;
    with 5 ms physics steps and a decimation of 4, (0, 4) is 0-20 ms. (0, 0): no delay and no random draw."""
