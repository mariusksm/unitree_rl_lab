"""The table of the acceptance suite (``eval_accept.sh``; Section 7 of the Unified-7 plan) from the results in one or
more directories, as Markdown (plain Python, no Isaac Sim).

    python scripts/rsl_rl/eval_accept_table.py eval/u7_accept
    python scripts/rsl_rl/eval_accept_table.py "run 6"=eval/u6_accept E=eval/e_accept S=eval/s3_accept

One column per directory. A cell is the value and, for rates, the number of cases it rests on with the 95 % range of a
binomial rate (Wilson); the robots of a run are not independent throw by throw, so the true range is wider (the plan
assumes 1.5 times). The last column is the target for the actor of the main run (the plan's column "Unified 7"). The
must rows come first: a value that misses its target is marked ``MISSED``, and without the must rows nothing is
accepted. The must rows are read without the reference (the deployment task) and, where the suite ran them, with it
(Unified's own task, where leaving the reference counts like a fall).

Rows that the suite does not produce: MuJoCo (``sim2sim/run.py``, on its own throws), the hours of the run and its
action noise at iteration 4000 (training log), and the wrists above the waiting pose without a reference.
"""

import csv
import json
import math
import os
import sys

FALLS = ("bad_orientation", "base_height")
TRACKING = ("anchor_pos", "anchor_ori", "ee_body_pos")


class Suite:
    """The results of one directory: ``<run>.json`` and ``<run>_throws.csv`` of ``eval_catch.py``."""

    def __init__(self, path: str):
        self.path = path
        self._json, self._rows = {}, {}

    def report(self, run: str) -> dict | None:
        if run not in self._json:
            file = os.path.join(self.path, run + ".json")
            self._json[run] = json.load(open(file)) if os.path.isfile(file) else None
        return self._json[run]

    def throws(self, run: str) -> list[dict]:
        if run not in self._rows:
            file = os.path.join(self.path, run + "_throws.csv")
            self._rows[run] = list(csv.DictReader(open(file))) if os.path.isfile(file) else []
        return self._rows[run]


def wilson(k: float, n: int) -> tuple[float, float]:
    """95 % range of a binomial rate, in percent."""
    if n == 0:
        return 0.0, 100.0
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def rate(pct: float | None, n: int | None) -> tuple[float, str] | None:
    """A rate given in percent of ``n`` cases, as (value, text)."""
    if pct is None or not n:
        return None
    lo, hi = wilson(pct / 100 * n, n)
    return pct, f"{pct:.1f} % (n = {n}; {lo:.1f}–{hi:.1f})"


def number(value: float | None, unit: str = "", digits: int = 2) -> tuple[float, str] | None:
    return None if value is None else (value, f"{value:.{digits}f}{unit}")


def get(d: dict | None, *keys):
    for key in keys:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def outcome_pct(r: dict | None, names) -> float | None:
    return None if r is None else sum(r["outcomes_pct"].get(k, 0.0) for k in names)


def caught(s: Suite, run: str):
    r = s.report(run)
    return None if r is None else rate(r["outcomes_pct"].get("ball_caught", 0.0), r.get("throws"))


def in_play(rows: list[dict]) -> list[dict]:
    return [t for t in rows if not t.get("beyond_reach") and float(t["launched"] or 0) > 0]


def caught_where(rows: list[dict], cond) -> tuple[float, str] | None:
    sel = [t for t in in_play(rows) if cond(t)]
    if not sel:
        return None
    return rate(100 * sum(t["outcome"] == "ball_caught" for t in sel) / len(sel), len(sel))


def value(t: dict, key: str) -> float:
    return float(t[key]) if t.get(key, "") != "" else math.nan


# ---- must rows (deployment task, and with the reference where the suite ran Unified's task) ----
def fall_after_visible_loss(s: Suite):
    a = get(s.report("hard"), "after_loss")
    return rate(get(a, "pct_fell"), get(a, "lost_balls"))


def left_after_visible_loss(s: Suite):
    a = get(s.report("unified"), "after_loss_by_lost_ball", "visible")
    if a is None or not a.get("lost_balls"):
        return None
    return rate(a.get("pct_fell", 0.0) + a.get("pct_left_reference", 0.0), a["lost_balls"])


def fall_ball_shown(s: Suite):
    a = get(s.report("shown50"), "ball_before_throw", "shown")
    return rate(get(a, "pct_fell_at_all"), get(a, "throws"))


def left_ball_shown(s: Suite):
    a = get(s.report("unified"), "ball_before_throw", "shown")
    return rate(get(a, "pct_ended_before_launch"), get(a, "throws"))


def fall_beyond(s: Suite):
    a = get(s.report("beyond"), "beyond_reach", "all")
    return rate(get(a, "pct_fell"), get(a, "launched"))


def left_beyond(s: Suite):
    a = get(s.report("unified_beyond"), "beyond_reach", "all")
    if a is None or not a.get("launched"):
        return None
    return rate(a.get("pct_fell", 0.0) + a.get("pct_left_reference", 0.0), a["launched"])


def falls(run: str):
    def f(s: Suite):
        r = s.report(run)
        return None if r is None else rate(outcome_pct(r, FALLS), r.get("throws"))

    return f


# ---- reported rows ----
def realistic(s: Suite):
    return caught_where(s.throws("realistic"), lambda t: int(float(t["pushes_flight"] or 0)) == 0)


def shown_minus_not(s: Suite):
    b = get(s.report("shown50"), "ball_before_throw")
    shown, plain = get(b, "shown", "pct_caught"), get(b, "not_shown", "pct_caught")
    if shown is None or plain is None:
        return None
    return shown - plain, f"{shown - plain:+.1f} points ({shown:.1f} against {plain:.1f} %)"


def against_hard(run: str):
    def f(s: Suite):
        c, h = caught(s, run), caught(s, "hard")
        if c is None:
            return None
        return c[0], c[1] + (f"; {c[0] - h[0]:+.1f} points against hard" if h else "")

    return f


def left_minus_right(s: Suite):
    rows = s.throws("hard")
    left = caught_where(rows, lambda t: value(t, "aim_lat_m") >= 0.10)
    right = caught_where(rows, lambda t: value(t, "aim_lat_m") <= -0.10)
    if left is None or right is None:
        return None
    return abs(left[0] - right[0]), f"{left[0] - right[0]:+.1f} points (left {left[0]:.1f}, right {right[0]:.1f} %)"


def wrists_near_reference(s: Suite):
    rows = [t for t in in_play(s.throws("unified")) if t.get("wait_hand_above_ref_m", "") != ""]
    if not rows:
        return None
    return rate(100 * sum(float(t["wait_hand_above_ref_m"]) <= 0.10 for t in rows) / len(rows), len(rows))


def from_report(run: str, *keys, unit: str = "", digits: int = 2, scale: float = 1.0):
    def f(s: Suite):
        v = get(s.report(run), *keys)
        return None if v is None else number(scale * v, unit, digits)

    return f


def hand_against_hand(s: Suite):
    r = s.report("hard")
    wait, held = get(r, "posture_wait", "hand_contact_N"), get(r, "posture_held", "hand_contact_N")
    if wait is None or held is None:
        return None
    return max(wait, held), f"{wait:.2f} N waiting, {held:.2f} N holding"


# (title, function, target text, test of the target or None, must row)
ROWS = [
    ("fell after a lost ball that stays visible (hard throws, the task's pushes; share of the lost balls)",
     fall_after_visible_loss, "≤ 4 %", lambda v: v <= 4.0, True),
    ("the same with the reference: fell or left it (visible lost balls of Unified's task)",
     left_after_visible_loss, "≤ 4 %", lambda v: v <= 4.0, True),
    ("ball reported before its throw, swaying and with the wind-up: throws with a fall",
     fall_ball_shown, "≤ 1 %", lambda v: v <= 1.0, True),
    ("the same with the reference: fell or left it before the launch",
     left_ball_shown, "≤ 1 %", lambda v: v <= 1.0, True),
    ("throws beyond reach (to the side, short, over the head), ball visible, no gate: fell",
     fall_beyond, "≤ 5 %", lambda v: v <= 5.0, True),
    ("the same with the reference: fell or left it", left_beyond, "≤ 5 %", lambda v: v <= 5.0, True),
    ("falls on hard throws (outcome of the throw)", falls("hard"), "≤ 1 %", lambda v: v <= 1.0, True),
    ("falls on realistic throws", falls("realistic"), "≤ 1 %", lambda v: v <= 1.0, True),
    ("realistic throws caught (no push during the flight)", realistic, "≥ 95 %", lambda v: v >= 95.0, False),
    ("hard throws caught", lambda s: caught(s, "hard"), "≥ 85 %", lambda v: v >= 85.0, False),
    ("hard throws, pushes every 1–2 s", lambda s: caught(s, "push"), "≥ 75 %", lambda v: v >= 75.0, False),
    ("hard throws, 6–9 s of waiting", lambda s: caught(s, "wait"), "≥ 85 %", lambda v: v >= 85.0, False),
    ("hard throws, perception 4–6 steps late", lambda s: caught(s, "delay"), "≥ 80 %", lambda v: v >= 80.0, False),
    ("Unified's own task (ball shown before half of the throws, lost ball hidden in half)",
     lambda s: caught(s, "unified"), "≥ 85 %", lambda v: v >= 85.0, False),
    ("Unified's own task, play config as it is", lambda s: caught(s, "unified_plain"), "reported", None, False),
    ("caught with the ball reported before the throw, against not reported",
     shown_minus_not, "at most 3 points less", lambda v: v >= -3.0, False),
    ("joint targets 20 ms late", against_hard("act20"), "reported", None, False),
    ("gains × 0.8", against_hard("gain08"), "reported", None, False),
    ("gains × 1.2", against_hard("gain12"), "reported", None, False),
    ("hard throws with the task's own ball (the numbers before 2026-12-02)",
     against_hard("hard_taskball"), "reported", None, False),
    ("posture factor P while holding", from_report("hard", "posture_held", "posture_P"), "≥ 0.98",
     lambda v: v >= 0.98, False),
    ("ball from the hold point while held",
     from_report("hard", "held", "hold_distance_m_mean", unit=" cm", digits=1, scale=100.0), "≤ 3 cm",
     lambda v: v <= 3.0, False),
    ("force on a palm while holding, median", from_report("hard", "held", "palm_force_N_median", unit=" N"),
     "reported", None, False),
    ("waiting steps with an arm joint above 60 % of its torque",
     from_report("hard", "waiting_arm_torque", "pct_steps_any_joint_over_60pct", unit=" %"), "< 0.5 %",
     lambda v: v < 0.5, False),
    ("hand against the other arm, mean force", hand_against_hand, "< 1 N", lambda v: v < 1.0, False),
    ("turn while waiting, median", from_report("hard", "wait_turn_deg_median", unit="°", digits=1), "≤ 3°",
     lambda v: v <= 3.0, False),
    ("caught, aim 0.10 m or more to the left against to the right", left_minus_right, "≤ 2 points apart",
     lambda v: v <= 2.0, False),
    ("with the reference: throws whose wrists stayed at most 10 cm above the reference's while waiting",
     wrists_near_reference, "≥ 90 %", lambda v: v >= 90.0, False),
]


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    suites = {}
    for arg in args:
        label, path = arg.split("=", 1) if "=" in arg else (os.path.basename(os.path.normpath(arg)), arg)
        suites[label] = Suite(path)
    for label, s in suites.items():
        hard = s.report("hard") or {}
        print(f"{label}: {s.path} ({hard.get('task', '?')}, {os.path.basename(str(hard.get('checkpoint', '?')))}, "
              f"{hard.get('num_envs', '?')} robots, measured ball: {hard.get('measured_ball', '?')})")
    print()
    for must in (True, False):
        print("**Must rows**" if must else "**Reported rows**")
        print()
        print("| | " + " | ".join(suites) + " | target (Unified 7) |")
        print("|---|" + "---|" * (len(suites) + 1))
        for title, func, target, test, is_must in ROWS:
            if is_must != must:
                continue
            cells = []
            for s in suites.values():
                result = func(s)
                if result is None:
                    cells.append("–")
                else:
                    v, text = result
                    cells.append(text + (" **MISSED**" if must and test is not None and not test(v) else ""))
            if any(c != "–" for c in cells):
                print(f"| {title} | " + " | ".join(cells) + f" | {target} |")
        print()


if __name__ == "__main__":
    main()
