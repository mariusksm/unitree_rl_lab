#!/bin/bash
# Evaluations of a Unified-7 checkpoint at a control point of its run (K10 of the Unified-7 plan, Section 6 there),
# all on fixed throw list 1 with the deterministic policy, and one table of what the control points ask for.
#
#   scripts/rsl_rl/eval_unified7_point.sh /abs/path/model_4000.pt eval/u7_4000
#   NUM_ENVS=128 STEPS=1500 scripts/rsl_rl/eval_unified7_point.sh ...        # smaller (default 512 robots x 60 s)
#   ONLY="easy final" scripts/rsl_rl/eval_unified7_point.sh ...              # some of the runs
#
# Runs (Unified7 = with the reference; the -Obs2 stage = the same actor under deployment conditions, no reference):
#   easy       Unified7, throws and perception of the curriculum at progress 0.1 (comparable between checkpoints
#              and with the sixth run at the same iterations)
#   final      Unified7, final throws, the measured ball
#   training   Unified7 as it is trained: measured ball, 15 % throws beyond reach, mirrored clips, half of the
#              cycles from FixStand, action delay 0-20 ms, gains 0.8-1.2
#   beyond     Unified7, every throw beyond reach (to the side, short, over the head)
#   delay20    Unified7, measured ball, joint targets 20 ms late
#   deploy         Advanced-S-Obs2, measured ball
#   deploy_beyond  Advanced-S-Obs2, every throw beyond reach
#   deploy_shown   Advanced-S-Obs2, every ball reported before its throw, with the wind-up
# Unified7's runs report the ball before half of the throws, hide the lost ball in half of them and keep the episode
# running 3 s after a loss; the deployment runs keep it running 5 s.
set -u
CK=${1:?checkpoint (absolute path)}
OUT=${2:?output directory}
T=Unitree-G1-29dof-BallCatch
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
COMMON=(--headless --checkpoint "$CK" --fixed_throws 1 --num_envs "${NUM_ENVS:-512}" --steps "${STEPS:-3000}")
REF=(--show_ball_before_throw 0.5 --hide_lost_ball 0.5 --after_loss_s 3)

run() {  # <name> <task> [options]
    local name=$1 task=$2
    shift 2
    if [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $name "; then return; fi
    echo "== $(date +%T) $name"
    timeout -s INT 3600 python "$HERE/eval_catch.py" "${COMMON[@]}" --task "$T-$task" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
    [ -f "$OUT/$name.json" ] || { echo "NO RESULT for $name:"; grep "Traceback" -A 12 "$OUT/$name.log" | tail -14; }
}

run easy Unified7 --curriculum_progress 0.1 "${REF[@]}"
run final Unified7 --measured_ball "${REF[@]}"
run training Unified7 --measured_ball --beyond_reach 0.15 --mirrored --fixstand 0.5 --action_delay_steps 0 4 \
    --gain_scale 0.8 1.2 "${REF[@]}"
run beyond Unified7 --measured_ball --beyond_reach "${REF[@]}"
run delay20 Unified7 --measured_ball --action_delay_steps 4 "${REF[@]}"
run deploy Advanced-S-Obs2 --measured_ball --after_loss_s 5
run deploy_beyond Advanced-S-Obs2 --measured_ball --beyond_reach --after_loss_s 5
run deploy_shown Advanced-S-Obs2 --measured_ball --show_ball_before_throw --windup --after_loss_s 5

python - "$OUT" <<'PY'
"""One table over the runs: what the control points of the plan read."""
import csv
import json
import os
import sys

out = sys.argv[1]
names = ("easy", "final", "training", "beyond", "delay20", "deploy", "deploy_beyond", "deploy_shown")


def pct(a, b):
    return f"{100.0 * a / b:.1f} %" if b else "-"


rows = []
for name in names:
    path = os.path.join(out, name + ".json")
    if not os.path.isfile(path):
        continue
    d = json.load(open(path))
    throws = list(csv.DictReader(open(os.path.join(out, name + "_throws.csv"))))
    play = [t for t in throws if not t.get("beyond_reach")]
    launched = [t for t in play if float(t["launched"] or 0) > 0]
    caught = [t for t in launched if t["outcome"] == "ball_caught"]
    falls = sum(d["outcomes_pct"].get(k, 0.0) for k in ("bad_orientation", "base_height"))
    left = sum(d["outcomes_pct"].get(k, 0.0) for k in ("anchor_pos", "anchor_ori", "ee_body_pos"))
    beyond = (d.get("beyond_reach") or {}).get("all") or {}
    by_ball = d.get("after_loss_by_lost_ball") or {}
    arm = d.get("waiting_arm_torque") or {}
    rows.append([
        name,
        str(len(play)),
        f"{d['outcomes_pct'].get('ball_caught', 0.0):.1f} %",
        pct(len(caught), len(launched)),
        f"{falls:.1f} / {left:.1f} %",
        (f"{beyond.get('pct_fell', 0.0):.1f} / {beyond.get('pct_left_reference', 0.0):.1f} % of {beyond.get('launched', 0)}"
         if beyond else "-"),
        (" / ".join(f"{(by_ball.get(k) or {}).get('pct_fell', 0.0) + (by_ball.get(k) or {}).get('pct_left_reference', 0.0):.0f} %"
                    f" of {(by_ball.get(k) or {}).get('lost_balls', 0)}" for k in ("visible", "hidden")) if by_ball else "-"),
        f"{arm.get('pct_steps_any_joint_over_60pct', float('nan')):.2f} %" if arm else "-",
    ])
header = ["run", "throws in play", "caught", "caught per launched throw", "fell / left the reference (outcomes)",
          "beyond reach: fell / left the reference", "after a loss, ball visible / hidden: fell or left",
          "waiting steps with an arm joint over 60 %"]
lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
text = "\n".join(lines)
open(os.path.join(out, "summary.md"), "w").write(text + "\n")
print(text)
for name in names:  # the split by a ball that was reported before the throw, as the evaluation prints it
    log = os.path.join(out, name + ".log")
    if os.path.isfile(log):
        for line in open(log, errors="replace"):
            if line.startswith("[eval] ball reported before the throw"):
                print(f"{name}: {line.strip()[7:]}")
PY
