"""Paired comparison of two evaluations on the same fixed throw list (``eval_catch.py --fixed_throws SEED`` with the same
task, scenario, options and ``--num_envs``): the per-throw records are matched by robot and throw index (columns ``env``
and ``throw_index``), so both checkpoints are compared on the same throws. The standard error of a difference then
comes only from the throws on which the two disagree, which is much smaller than for two independent runs.

    python scripts/rsl_rl/eval_catch_paired.py A=eval/a/base_throws.csv B=eval/b/base_throws.csv
    python scripts/rsl_rl/eval_catch_paired.py A=... B=... --by speed_h_mps 3.5 4.5    # "caught" also per bin

Every robot works through its list at its own pace (a dropped ball ends an episode earlier than a caught one), so only
throws that both runs finished are compared; the last throws of a robot may be missing in one of them. As a check that
the lists match, the parameters a throw draws from the list (perception delay, ball hidden near the body, ball reported
before the throw, lost ball hidden; since 2026-12-02 also the kind of a throw beyond reach, a mirrored clip and a
FixStand start) must agree on the matched throws; the script reports the share that does. Pushes, tracker dropouts and
measurement noise are not part of the list (``--no_push`` gives the tightest pairing).

Throws aimed beyond reach (column ``beyond_reach`` of ``eval_catch.py --beyond_reach``) are not in play: they are left
out of the rows below and get a table of their own (fell, left the reference).

``--by COLUMN EDGE [EDGE ...]`` adds the row "caught" for the matched throws in play binned by a numeric column of the
records (its value in A; below the first edge, between the edges, from the last edge on), e.g. the horizontal ball
speed, to see where two runs differ.

Rows: caught; fell (before or after a loss); left the reference (Unified: a tracking termination, also in the window
after a loss); lost. For each: the rate in A and B on the matched throws, the difference B - A with its paired
standard error, the standard error two independent runs of that size would have, and how many throws only A or only B
counted (e.g. for "caught": caught by A but not by B, and the reverse).
"""

import csv
import math
import sys

FALLS = ("bad_orientation", "base_height")
TRACKING = ("anchor_pos", "anchor_ori", "ee_body_pos")
LOSSES = ("ball_dropped", "ball_missed")
CHECKED = ("obs_delay_steps", "hidden_in_zone", "shown_before", "lost_hidden", "beyond_reach", "mirrored",
           "fixstand_start")
METRICS = {
    "caught": lambda r: r["outcome"] == "ball_caught",
    "fell": lambda r: r["outcome"] in FALLS or r.get("post_loss_end") == "fell",
    "left the reference": lambda r: r["outcome"] in TRACKING or r.get("post_loss_end") == "left_reference",
    "lost": lambda r: r["outcome"] in LOSSES,
}


def load(path: str) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if rows and ("env" not in rows[0] or "throw_index" not in rows[0]):
        sys.exit(f"{path}: no columns env and throw_index (per-throw records of eval_catch.py since 2026-11-24 needed)")
    return {(int(r["env"]), int(r["throw_index"])): r for r in rows}


def paired_row(name: str, f, a: dict, b: dict, keys: list) -> str:
    """One table row: the rate of ``f`` in both runs on the matched throws ``keys`` and their paired difference."""
    n = len(keys)
    xa = [1.0 if f(a[k]) else 0.0 for k in keys]
    xb = [1.0 if f(b[k]) else 0.0 for k in keys]
    rate_a, rate_b = sum(xa) / n, sum(xb) / n
    d = [y - x for x, y in zip(xa, xb)]
    mean = sum(d) / n
    var = sum((v - mean) ** 2 for v in d) / max(1, n - 1)
    se_paired = math.sqrt(var / n)
    se_indep = math.sqrt((rate_a * (1 - rate_a) + rate_b * (1 - rate_b)) / n)
    only_a = sum(1 for x, y in zip(xa, xb) if x > y)
    only_b = sum(1 for x, y in zip(xa, xb) if y > x)
    return (f"| {name} | {n} | {100 * rate_a:.2f} % | {100 * rate_b:.2f} % | {100 * mean:+.2f} | {100 * se_paired:.2f} | "
            f"{100 * se_indep:.2f} | {only_a} | {only_b} |")


def main():
    argv = sys.argv[1:]
    by = None
    if "--by" in argv:
        at = argv.index("--by")
        by, argv = argv[at + 1:], argv[:at]
        if len(by) < 2:
            sys.exit("--by needs a column and at least one edge")
    args = [a.split("=", 1) for a in argv]
    if len(args) != 2 or any(len(a) != 2 for a in args):
        sys.exit(__doc__)
    (la, pa), (lb, pb) = args
    a, b = load(pa), load(pb)
    matched = sorted(set(a) & set(b))
    print(f"{la}: {len(a)} throws, {lb}: {len(b)} throws, matched by robot and throw index: {len(matched)}")
    if not matched:
        return
    agree = {c: [a[k][c] == b[k][c] for k in matched if c in a[k] and c in b[k]
                 and (c == "beyond_reach" or (a[k][c] != "" and b[k][c] != ""))] for c in CHECKED}
    print("same throw parameters on the matched throws: "
          + ", ".join(f"{c} {100 * sum(v) / len(v):.1f} % of {len(v)}" for c, v in agree.items() if v))
    # throws aimed beyond reach are not in play (records from before 2026-12-02 have no such column)
    beyond = [k for k in matched if a[k].get("beyond_reach") or b[k].get("beyond_reach")]
    keys = [k for k in matched if not (a[k].get("beyond_reach") or b[k].get("beyond_reach"))]
    header = (f"| | throws | {la} | {lb} | {lb} - {la} (points) | paired SE | SE of independent runs | only {la} | "
              f"only {lb} |\n|---|---|---|---|---|---|---|---|---|")
    if keys:
        print(f"\nthrows in play: {len(keys)}\n")
        print(header)
        for name, f in METRICS.items():
            print(paired_row(name, f, a, b, keys))
    if by and keys:
        column, edges = by[0], [float(e) for e in by[1:]]
        if column not in a[keys[0]]:
            sys.exit(f"--by: the records have no column {column}")
        bounds = [-math.inf] + edges + [math.inf]
        print(f"\ncaught, by {column} (its value in {la}; throws without a value are in no bin)\n")
        print(header)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            sel = [k for k in keys if a[k][column] != "" and lo <= float(a[k][column]) < hi]
            label = f"{column} < {hi:g}" if lo == -math.inf else (f"{column} ≥ {lo:g}" if hi == math.inf
                                                                 else f"{column} {lo:g} to {hi:g}")
            if sel:
                print(paired_row(label, METRICS["caught"], a, b, sel))
    if beyond:
        print(f"\nthrows beyond reach: {len(beyond)}\n")
        print(header)
        for name in ("fell", "left the reference"):
            print(paired_row(name, METRICS[name], a, b, beyond))


if __name__ == "__main__":
    main()
