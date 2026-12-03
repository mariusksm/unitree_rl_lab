"""Does the numpy perception (``sim2sim/ball.py``) give the same ball terms as Isaac?

Replays the true states recorded by ``record_ball_obs.py`` through ``ball.Perception`` (one per env, reset at every
new throw, as the Isaac command) and compares the actor's ball terms (``ball_state``, ``ball_visible`` and
``ball_intercept``; with a recording of observation contract 2 also ``ball_in_flight`` and ``ball_meas_age``) with the
observations Isaac computed, plus the catch-box test. With a deterministic recording they must agree to float
precision; the coverage lines show how many steps were measured, coasted and lost, and with contract 2 in how many the
flight flag was set and in how many a launched, visible ball had none.

    python sim2sim/tools/check_ball_obs.py ball_obs.npz
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ball import Perception  # noqa: E402  # isort: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    args = parser.parse_args()
    d = np.load(args.recording)
    cfg = json.loads(str(d["perception"]))
    # recordings from before observation contract 2 hold neither the term list nor the intercept parameters
    terms_recorded = d["ball_terms"] if "ball_terms" in d else ("ball_state", "ball_visible", "ball_intercept")
    names = tuple(str(n) for n in terms_recorded)
    intercept = json.loads(str(d["intercept"])) if "intercept" in d else None
    contract_2 = bool(cfg.get("flight_flag"))
    steps, envs = d["reset"].shape
    has_windup = "windup_index" in d
    print(f"{steps} steps x {envs} envs, deterministic: {bool(d['deterministic'])}, terms {names}, perception {cfg}")

    worst = {name: 0.0 for name in names}
    zone_mismatch, compared = 0, 0
    measured = coasted = lost = 0
    flagged = unflagged = 0  # contract 2: steps with the flight flag; steps with a launched, visible ball without it
    for e in range(envs):
        perception = Perception(cfg, float(d["step_dt"]), np.random.default_rng(e), intercept=intercept)
        started = False
        for t in range(steps):
            if d["reset"][t, e]:
                # the wind-up of the new throw as Isaac drew it (recordings since the Unified-7 work packages)
                windup = (d["windup_index"][t, e], d["windup_scale"][t, e], d["windup_dir"][t, e]) if has_windup else None
                perception.reset(windup=windup)
                started = True
            if not started:
                continue  # the perception state before the first recorded reset is unknown
            ball_pos, ball_vel = d["ball_pos"][t, e], d["ball_vel"][t, e]
            root_pos, root_quat = d["root_pos"][t, e], d["root_quat"][t, e]
            zone_mismatch += perception.in_zone(ball_pos, root_pos, root_quat) != bool(d["in_zone"][t, e])
            launched = bool(d["launched"][t, e])
            touching = launched and not bool(d["airborne"][t, e]) if contract_2 else False
            contact = {}
            if contract_2 and "contact_run" in d:  # recordings since the contact is counted in physics steps
                contact = {"contact_run_s": float(d["contact_run"][t, e]), "contact_whole": bool(d["contact_whole"][t, e])}
            perception.update(
                launched, float(d["time_since_throw"][t, e]), ball_pos, ball_vel, root_pos, root_quat, touching=touching,
                time_to_launch=float(d["time_to_launch"][t, e]) if has_windup else 0.0, **contact,
            )
            terms = perception.actor_terms()
            for name in names:
                worst[name] = max(worst[name], float(np.abs(terms[name] - d[name][t, e]).max()))
            compared += 1
            if perception.visible:
                measured += perception.steps_since_measurement == 0
                coasted += perception.steps_since_measurement > 0
            else:
                lost += perception.steps_since_measurement < 1_000_000
            flagged += perception.in_flight
            unflagged += perception.visible and launched and not perception.in_flight

    print(f"compared {compared} steps: measured {measured}, coasted {coasted}, lost after a measurement {lost}")
    print(f"catch box test differs in {zone_mismatch} steps")
    if contract_2:
        print(f"contract 2: flight flag set in {flagged} steps, a launched visible ball without it in {unflagged} steps")
    for name, err in worst.items():
        print(f"{name:15s} max |numpy - Isaac| = {err:.2e}")
    ok = all(err < 1e-3 for err in worst.values()) and zone_mismatch == 0
    print("OK: the port reproduces Isaac" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
