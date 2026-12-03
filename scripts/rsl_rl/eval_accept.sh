#!/bin/bash
# The acceptance suite of the Unified-7 plan (its Section 7) for one checkpoint: deterministic policy, fixed throw
# list 1, the deployment lifecycle (start from FixStand, several throws per episode, aimed at the robot at the launch,
# 5 s after a loss) and Unified's own task, and the table of the must rows and the reported rows.
#
#   scripts/rsl_rl/eval_accept.sh /abs/path/model_29999.pt eval/u7_accept
#   # an actor of the old observation contract (the sixth Unified run; E and S without a Unified task):
#   DEPLOY_TASK=Advanced-S UNIFIED_TASK=Unified scripts/rsl_rl/eval_accept.sh /abs/path/model_29999.pt eval/u6_accept
#   DEPLOY_TASK=Advanced-S UNIFIED_TASK=none scripts/rsl_rl/eval_accept.sh /abs/path/model_3999.pt eval/e_accept
#   NUM_ENVS=256 STEPS=3000 LOSSES=500 ONLY="hard beyond" scripts/rsl_rl/eval_accept.sh ...     # smaller, some runs
#
# Environment: DEPLOY_TASK (default Advanced-S-Obs2) and UNIFIED_TASK (default Unified7; "none" skips its runs), both
# without the prefix Unitree-G1-29dof-BallCatch-; NUM_ENVS (512); STEPS (9000 = 180 s per run); LOSSES (3000: the
# safety runs go on until that many lost balls have their window on record, at most LOSS_STEPS = 4 x STEPS); BALL
# ("measured": the ball and the floor of the drop measurement, the default; "task": the task's own); ONLY (names).
#
# Runs in the deployment task, all with 5 s after a loss and the lost ball visible:
#   hard        the task's throws (E's wide ranges) with its pushes, until LOSSES losses: caught, falls, the fall after
#               a visible loss, posture, hold, palm force, torques, turning, left against right
#   realistic   throws as the recorded ones (eval_catch.py --scenario realistic)
#   push        pushes every 1-2 s          wait   6-9 s of waiting          delay   perception 4-6 steps late
#   shown50     the ball reported before half of the throws, with the wind-up: falls, and caught against not reported
#   beyond      every throw beyond reach (to the side, short, over the head), until LOSSES losses
#   act20       joint targets 20 ms late    gain08, gain12   gains x 0.8 and x 1.2
#   hard_taskball   the hard throws with the task's own ball (only with BALL=measured: the link to older numbers)
# Runs in Unified's task (with the reference; leaving it counts like a fall):
#   unified         ball reported before half of the throws, lost ball hidden in half, 3 s after a loss
#   unified_beyond  the same with every throw beyond reach
#   unified_plain   the play config as it is
# Takes about 3.5 h at the default size (one Isaac process per run). MuJoCo is not part of it (sim2sim/run.py).
set -u
CK=${1:?checkpoint (absolute path)}
OUT=${2:?output directory}
T=Unitree-G1-29dof-BallCatch
DEPLOY=${DEPLOY_TASK:-Advanced-S-Obs2}
UNIFIED=${UNIFIED_TASK:-Unified7}
STEPS=${STEPS:-9000}
LOSSES=${LOSSES:-3000}
LOSS_STEPS=${LOSS_STEPS:-$((4 * STEPS))}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
BALL_KIND=${BALL:-measured}
BALL_OPT=()
[ "$BALL_KIND" = measured ] && BALL_OPT=(--measured_ball)
COMMON=(--headless --checkpoint "$CK" --fixed_throws 1 --num_envs "${NUM_ENVS:-512}")
DEP=(--after_loss_s 5 "${BALL_OPT[@]}")
REF=(--show_ball_before_throw 0.5 --hide_lost_ball 0.5 --after_loss_s 3 "${BALL_OPT[@]}")
UNTIL=(--steps "$LOSS_STEPS" --until_losses "$LOSSES")

run() {  # <name> <task> [options of eval_catch.py]
    local name=$1 task=$2
    shift 2
    if [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $name "; then return; fi
    if [ "$task" = none ]; then return; fi
    echo "== $(date +%T) $name"
    rm -f "$OUT/$name.json"
    timeout -s INT 14400 python "$HERE/eval_catch.py" "${COMMON[@]}" --task "$T-$task" --out "$OUT/$name" "$@" \
        > "$OUT/$name.log" 2>&1
    # Isaac Sim exits with 0 even after an error, so success means: the result file exists
    [ -f "$OUT/$name.json" ] || { echo "NO RESULT for $name:"; grep "Traceback" -A 12 "$OUT/$name.log" | tail -14; }
}

run hard "$DEPLOY" "${UNTIL[@]}" "${DEP[@]}"
run realistic "$DEPLOY" --steps "$STEPS" --scenario realistic "${DEP[@]}"
run push "$DEPLOY" --steps "$STEPS" --scenario push "${DEP[@]}"
run wait "$DEPLOY" --steps "$STEPS" --scenario wait "${DEP[@]}"
run delay "$DEPLOY" --steps "$STEPS" --scenario delay "${DEP[@]}"
run shown50 "$DEPLOY" --steps "$STEPS" --show_ball_before_throw 0.5 --windup "${DEP[@]}"
run beyond "$DEPLOY" "${UNTIL[@]}" --beyond_reach "${DEP[@]}"
run act20 "$DEPLOY" --steps "$STEPS" --action_delay_steps 4 "${DEP[@]}"
run gain08 "$DEPLOY" --steps "$STEPS" --gain_scale 0.8 "${DEP[@]}"
run gain12 "$DEPLOY" --steps "$STEPS" --gain_scale 1.2 "${DEP[@]}"
[ "$BALL_KIND" = measured ] && run hard_taskball "$DEPLOY" --steps "$STEPS" --after_loss_s 5
run unified "$UNIFIED" --steps "$STEPS" "${REF[@]}"
run unified_beyond "$UNIFIED" --steps "$STEPS" --beyond_reach "${REF[@]}"
run unified_plain "$UNIFIED" --steps "$STEPS"

python "$HERE/eval_accept_table.py" "$OUT" | tee "$OUT/accept.md"
