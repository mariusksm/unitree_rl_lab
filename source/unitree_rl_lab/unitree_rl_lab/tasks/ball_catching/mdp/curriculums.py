from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg


def _progress(env: ManagerBasedRLEnv, start_step: int, end_step: int) -> float:
    """Linear training progress in [0, 1] based on the common step counter."""
    if end_step <= start_step:
        return 1.0
    return min(max((env.common_step_counter - start_step) / (end_step - start_step), 0.0), 1.0)


def _lerp(a, b, p: float):
    """Linear interpolation for floats, ints (rounded) and (nested) tuples/lists of them."""
    if isinstance(a, (tuple, list)):
        return type(a)(_lerp(ai, bi, p) for ai, bi in zip(a, b))
    if isinstance(a, int) and isinstance(b, int):
        # int fields (e.g. secure_steps) are compared with ==/>= against step counters
        return int(round(a + (b - a) * p))
    return a + (b - a) * p


def modify_reward_weight_linear(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    """Linearly anneal a reward term's weight from ``start_weight`` to ``end_weight``.

    Used to taper posture crutches (base height, flat orientation, arm deviation)
    once the policy has learned to stand, so it becomes free to crouch/lean/reach
    for the ball. Returns the current weight for logging.
    """
    p = _progress(env, start_step, end_step)
    weight = start_weight + (end_weight - start_weight) * p
    env.reward_manager.get_term_cfg(term_name).weight = weight
    return weight


def ramp_ball_visibility(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    start_step: int,
    end_step: int,
    show_parked_final: float,
    hide_lost_final: float,
    command_name: str = "ball_throw",
) -> float:
    """Ramp the ball the robot should not react to (Advanced-S): the share of the throws whose ball is reported before
    the launch rises from 0 to ``show_parked_final``, the share whose lost ball is hidden falls from 1 to
    ``hide_lost_final``, linearly between the env steps ``start_step`` and ``end_step``. The command reads both shares
    when it arms the next throw. Returns the progress for logging."""
    p = _progress(env, start_step, end_step)
    cfg = env.command_manager.get_term(command_name).cfg
    cfg.show_parked_ball_prob = show_parked_final * p
    cfg.hide_lost_ball_prob = 1.0 - (1.0 - hide_lost_final) * p
    return p


def ball_throw_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    easy: dict,
    final: dict,
    start_step: int,
    end_step: int,
    command_name: str = "ball_throw",
) -> float:
    """Widen the BallCommand throw distribution from ``easy`` to ``final`` values.

    ``easy``/``final`` map BallCommandCfg field names (e.g. ``apex_height_range``,
    ``throw_direction_range``, ``secure_steps``) to values; each field is linearly
    interpolated over training progress. New throws sample from the updated cfg
    immediately. Returns the progress in [0, 1] for logging.
    """
    p = _progress(env, start_step, end_step)
    cfg = env.command_manager.get_term(command_name).cfg
    for key, easy_val in easy.items():
        setattr(cfg, key, _lerp(easy_val, final[key], p))
    return p


class throw_difficulty(ManagerTermBase):
    """Difficulty of the throws and of the perception raised by success (K5 of the Unified-7 plan, for a run from
    scratch; ``success_gated_difficulty`` serves the fine-tuned stages D and E).

    ``easy`` and ``final`` map ``BallCommandCfg`` fields to their values at difficulty 0 and 1, as for
    ``ball_throw_curriculum``, which raised them linearly over the training steps. That schedule did not ask whether the
    policy kept up: in the sixth Unified run the catch rate fell from 69 to 40 % around iteration 10 400. Here one
    difficulty in [0, 1] rises by ``step`` per call while the success rate of the finished throws is at least ``up``
    and falls by ``step`` while it is below ``down`` (an exponential moving average over the calls, ``smoothing``).

    - **Per throw** (``per_throw``: where the throw comes from and its launch noise): the ball command draws a level
      uniform in [0, difficulty] for every throw and stages these fields at that level
      (``BallCommandCfg.staged_easy``), so the easy throws stay in the mix.
    - **For all throws** (the other fields: the hold rules and the perception): set at the difficulty itself. At
      difficulty 1 every throw then has the perception assumed for the robot, not a mix that mostly has less.
    - **Floor by time:** the difficulty is at least the share of the way from ``floor_start_step`` to
      ``floor_end_step`` (env steps), but at most ``floor_max``. A policy that catches nothing yet still gets off the
      easiest throws; above ``floor_max`` only success raises the difficulty.
    - **What counts:** throws that were launched and are in play (``BallCommand.not_in_play``: throws beyond reach do
      not count). A success is ``ball_caught``, a failure any of ``failure_terms`` (a lost ball; in Unified also
      leaving the reference after the launch). The term is called at resets only, so a Unified cycle that ends
      without one (the ball neither held to the end nor lost when its clip ends, 5 % of the sixth run's throws) is
      not counted.
    - **State:** ``state()`` / ``load_state()`` hold the difficulty and the success rate; ``train.py`` saves them with
      every checkpoint and restores them on a resume. ``success_gated_difficulty`` starts over at every resume.

    Called at every reset, before the terminations and the command are reset. Logged as
    ``Curriculum/<term>/difficulty``, ``/success_rate`` and ``/floor``.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.command = env.command_manager.get_term(params.get("command_name", "ball_throw"))
        self.easy, self.final = dict(params["easy"]), dict(params["final"])
        self.per_throw = tuple(params.get("per_throw", ()))
        command_cfg = self.command.cfg
        # a misspelled field would be set on the config and change nothing (pitfall 13)
        unknown = [k for k in (*self.easy, *self.per_throw) if not hasattr(command_cfg, k) or k not in self.final]
        unknown += [k for k in self.per_throw if k not in self.easy]
        if unknown:
            raise ValueError(f"throw_difficulty: no such field of the ball command, or no easy / final value: {unknown}")
        self.difficulty = float(params.get("start", 0.0))
        self.success_rate = 0.0
        self.floor = 0.0
        command_cfg.staged_easy = {key: self.easy[key] for key in self.per_throw}
        for key in self.per_throw:  # the command stages these between the easy value and the field's own
            setattr(command_cfg, key, self.final[key])
        self._apply()

    def _apply(self):
        command_cfg = self.command.cfg
        command_cfg.difficulty = self.difficulty
        for key, easy in self.easy.items():
            if key not in self.per_throw:
                setattr(command_cfg, key, _lerp(easy, self.final[key], self.difficulty))

    def state(self) -> dict[str, float]:
        return {"difficulty": self.difficulty, "success_rate": self.success_rate}

    def load_state(self, state: dict[str, float]):
        self.difficulty = float(state["difficulty"])
        self.success_rate = float(state["success_rate"])
        self._apply()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        easy: dict,
        final: dict,
        per_throw: tuple = (),
        failure_terms: tuple = ("ball_dropped", "ball_missed"),
        up: float = 0.7,
        down: float = 0.5,
        step: float = 1e-4,
        smoothing: float = 0.01,
        start: float = 0.0,
        floor_start_step: int = 0,
        floor_end_step: int = 0,
        floor_max: float = 0.0,
        command_name: str = "ball_throw",
    ) -> dict[str, float]:
        tm = env.termination_manager
        counted = self.command.launched[env_ids] & ~self.command.not_in_play[env_ids]
        failed = torch.zeros_like(counted)
        for name in failure_terms:
            if name in tm.active_terms:
                failed = failed | tm.get_term(name)[env_ids]
        failures = int((failed & counted).sum())
        successes = int((tm.get_term("ball_caught")[env_ids] & counted).sum()) if "ball_caught" in tm.active_terms else 0
        if successes + failures > 0:
            self.success_rate += smoothing * (successes / (successes + failures) - self.success_rate)
            if self.success_rate >= up:
                self.difficulty = min(1.0, self.difficulty + step)
            elif self.success_rate < down:
                self.difficulty = max(0.0, self.difficulty - step)
        self.floor = min(floor_max, _progress(env, floor_start_step, floor_end_step)) if floor_max > 0.0 else 0.0
        self.difficulty = max(self.difficulty, self.floor)
        self._apply()
        return {"difficulty": self.difficulty, "success_rate": self.success_rate, "floor": self.floor}


class success_gated_difficulty(ManagerTermBase):
    """Success-gated curriculum (as in Phillip's g1-catch; Advanced-D and -E): a difficulty in [0, 1] that rises by
    ``step`` per call while the success rate of the finished throws is at least ``up`` and falls by ``step`` while it is
    below ``down``. The success rate is an exponential moving average over the calls (``smoothing`` per call). The
    consumer draws a level uniform in [0, difficulty] per sample, so easier samples stay in the mix (against
    forgetting).

    Called at every reset, before the terminations and the command are reset: a completed catch counts as a success, a
    dropped or missed ball or a fall as a failure, a throw cut off by the time-out not at all. With one throw per
    episode the ``ball_caught`` termination marks the success; with several (``throws_completed`` of the command) each
    completed throw counts at the next call after it happened, not only when its episode ends: episodes end early by a
    failure but late after successes, so counting at the episode end would see the failures first.

    ``target``: ``"pushes"`` sets ``difficulty`` of the event term ``push_robot`` (pushes in the ball phase, D),
    ``"throws"`` the ball command's ``difficulty`` (throw distribution, E). ``start`` is the difficulty at the start;
    a resumed training starts there again and climbs back while the policy succeeds. Logged as
    ``Curriculum/<term>/difficulty`` and ``/success_rate``.
    """

    FAILURES = ("ball_dropped", "ball_missed", "base_height", "bad_orientation")

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.difficulty = float(cfg.params.get("start", 0.0))
        self.success_rate = 0.0
        self._counted = torch.zeros(env.num_envs, device=env.device)  # completed throws already counted, per env
        self._apply(env, cfg.params["target"], cfg.params.get("command_name", "ball_throw"))

    def _apply(self, env: ManagerBasedRLEnv, target: str, command_name: str):
        if target == "pushes":
            env.event_manager.get_term_cfg("push_robot").params["difficulty"] = self.difficulty
        elif target == "throws":
            env.command_manager.get_term(command_name).cfg.difficulty = self.difficulty
        else:
            raise ValueError(f"success_gated_difficulty: unknown target '{target}' (pushes, throws)")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        target: str,
        up: float = 0.7,
        down: float = 0.5,
        step: float = 1e-4,
        smoothing: float = 0.01,
        start: float = 0.0,
        command_name: str = "ball_throw",
    ) -> dict[str, float]:
        tm = env.termination_manager
        failed = None
        for name in self.FAILURES:
            if name in tm.active_terms:
                hit = tm.get_term(name)[env_ids]
                failed = hit if failed is None else failed | hit
        failures = int(failed.sum()) if failed is not None else 0
        successes = int(tm.get_term("ball_caught")[env_ids].sum()) if "ball_caught" in tm.active_terms else 0
        command = env.command_manager.get_term(command_name)
        if "throws_completed" in command.metrics:
            completed = command.metrics["throws_completed"]
            successes += int((completed - self._counted).sum())
            self._counted = completed.clone()
            self._counted[env_ids] = 0.0  # the command zeroes the counts of the resetting envs right after this call
        if successes + failures > 0:
            self.success_rate += smoothing * (successes / (successes + failures) - self.success_rate)
            if self.success_rate >= up:
                self.difficulty = min(1.0, self.difficulty + step)
            elif self.success_rate < down:
                self.difficulty = max(0.0, self.difficulty - step)
            self._apply(env, target, command_name)
        return {"difficulty": self.difficulty, "success_rate": self.success_rate}


class out_of_play_monitor(ManagerTermBase):
    """Logs only, changes nothing: does the robot leave its reference more often when a ball that is not in play is
    in view? (Unified 7; the plan's check that the visible ball is learned from scratch, read during the run instead
    of at an evaluation.)

    Four rates, each the share of the episodes of its group that ended by one of ``leave_terms`` (the tracking
    terminations), as the ratio of two exponential moving averages over the calls (``smoothing``):

    - ``wait_left_shown`` / ``wait_left_unseen``: the episode ended before its throw was launched, among the episodes
      whose ball was reported in the thrower's hand / not reported before the launch;
    - ``loss_left_visible`` / ``loss_left_hidden``: among the episodes that ended after their throw was lost, with
      the lost ball still reported / hidden from then on.

    A policy that ignores a ball that is not in play has equal rates within each pair. Throws beyond reach are part
    of the second pair. Logged as ``Curriculum/<term>/<rate>``; the values of the first calls are noisy.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.command = env.command_manager.get_term(cfg.params.get("command_name", "ball_throw"))
        names = ("wait_left_shown", "wait_left_unseen", "loss_left_visible", "loss_left_hidden")
        self._hits = dict.fromkeys(names, 0.0)
        self._count = dict.fromkeys(names, 0.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        leave_terms: tuple = ("anchor_pos", "anchor_ori", "ee_body_pos"),
        smoothing: float = 0.02,
        command_name: str = "ball_throw",
    ) -> dict[str, float]:
        tm, command = env.termination_manager, self.command
        if env.common_step_counter == 0:  # the reset at start-up ends no episode
            return {name: 0.0 for name in self._hits}
        left = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
        for name in leave_terms:
            if name in tm.active_terms:
                left = left | tm.get_term(name)[env_ids]
        launched, lost = command.launched[env_ids], command.throw_failed[env_ids]
        shown, hidden = command._show_parked[env_ids], command._hide_lost[env_ids]
        groups = {
            "wait_left_shown": (shown, left & ~launched),
            "wait_left_unseen": (~shown, left & ~launched),
            "loss_left_visible": (lost & ~hidden, left),
            "loss_left_hidden": (lost & hidden, left),
        }
        out = {}
        for name, (member, hit) in groups.items():
            self._count[name] += smoothing * (float(member.sum()) - self._count[name])
            self._hits[name] += smoothing * (float((member & hit).sum()) - self._hits[name])
            out[name] = self._hits[name] / self._count[name] if self._count[name] > 1e-9 else 0.0
        return out
