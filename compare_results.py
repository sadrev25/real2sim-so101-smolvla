"""
compare_results.py - turn the per-episode CSVs written by `mujoco_inference.py --out ...` into
README-ready tables: success rates with 95% Wilson intervals, a per-task breakdown, and (when two
runs used the same --seed and --episodes) a paired comparison.

Usage:
  python compare_results.py "fine-tuned 12k=results12k.csv" "base, not fine-tuned=results_base.csv"
  python compare_results.py "12k=results12k.csv" "8k=results8k.csv" "12k, residual off=results12k_nores.csv"

Needs only the standard library. Chance level for the 3-bowl task is 1/3.
"""

import csv
import math
import sys
from math import comb

BOWLS = ["normal", "marked", "discard"]


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})"


def exact_mcnemar(b, c):
    """Two-sided exact p-value for discordant pair counts b and c (sign test, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, p)


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["episode"] = int(r["episode"])
        for key in ("success", "reached_any", "dwell_success"):
            r[key] = int(r[key])
    return rows


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    runs = []
    for a in argv:
        if "=" not in a:
            raise SystemExit(f'argument "{a}" must look like  "label=path.csv"')
        label, path = a.rsplit("=", 1)
        runs.append((label.strip(), load(path)))

    print("## Closed-loop results (dwell success: the first bowl held for the dwell time is the target)\n")
    print("| Run | Episodes | Dwell success (95% CI) | Reached target at any time | Ended at correct bowl |")
    print("|---|---|---|---|---|")
    for label, rows in runs:
        n = len(rows)
        print(f"| {label} | {n} | {fmt(sum(r['dwell_success'] for r in rows), n)} | "
              f"{fmt(sum(r['reached_any'] for r in rows), n)} | {fmt(sum(r['success'] for r in rows), n)} |")
    print("\nChance level (picking a bowl at random): 33%.\n")

    print("## Dwell success per task\n")
    print("| Run | " + " | ".join(BOWLS) + " |")
    print("|---|" + "---|" * len(BOWLS))
    for label, rows in runs:
        cells = []
        for b in BOWLS:
            sub = [r for r in rows if r["target"] == b]
            cells.append(f"{sum(r['dwell_success'] for r in sub)}/{len(sub)}")
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\n## Which bowl the arm held first (rows = target, columns = first bowl held)\n")
    for label, rows in runs:
        print(f"**{label}**\n")
        print("| target | " + " | ".join(BOWLS) + " | none |")
        print("|---|" + "---|" * (len(BOWLS) + 1))
        for tb in BOWLS:
            sub = [r for r in rows if r["target"] == tb]
            cnt = [sum(r["first_dwell"] == b for r in sub) for b in BOWLS + ["none"]]
            print(f"| {tb} | " + " | ".join(str(c) for c in cnt) + " |")
        print()

    # paired comparison of every run against the first one (same episodes -> same start poses and targets)
    base_label, base_rows = runs[0]
    for label, rows in runs[1:]:
        same = (len(rows) == len(base_rows) and
                all(a["episode"] == b["episode"] and a["target"] == b["target"] for a, b in zip(base_rows, rows)))
        print(f"## Paired comparison: {label}  vs  {base_label}\n")
        if not same:
            print("The two runs do not cover the same episodes and targets (different --seed or --episodes), "
                  "so no paired test is shown.\n")
            continue
        both = sum(a["dwell_success"] and b["dwell_success"] for a, b in zip(base_rows, rows))
        only_base = sum(a["dwell_success"] and not b["dwell_success"] for a, b in zip(base_rows, rows))
        only_other = sum(b["dwell_success"] and not a["dwell_success"] for a, b in zip(base_rows, rows))
        neither = len(rows) - both - only_base - only_other
        print(f"| | {label} succeeds | {label} fails |")
        print("|---|---|---|")
        print(f"| **{base_label}** succeeds | {both} | {only_base} |")
        print(f"| **{base_label}** fails | {only_other} | {neither} |")
        p = exact_mcnemar(only_base, only_other)
        print(f"\nEpisodes where only one run succeeded: {only_base} ({base_label}) vs {only_other} ({label}); "
              f"exact sign-test p = {p:.3f}. "
              f"{'The difference is unlikely to be chance.' if p < 0.05 else 'Not significant at this sample size.'}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
