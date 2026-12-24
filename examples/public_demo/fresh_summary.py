"""One table for several fresh benchmark sets: each route's results with 95% ranges.

Usage:
    python examples/public_demo/fresh_summary.py <run> <bench dir> [<bench dir> ...]

Reads <bench>/runs/<run>/repaired*/repair_scores.csv (written by `conductor score`) and, per route
(repair folder), reports over all the sets together: cases right, cases left for a person, occlusions
filled (with the exact 95% range for each count), ccDice and Betti-0 error after repair (mean with a
bootstrap 95% range), and the per-set "right" counts. A route missing from a set, or with cases missing,
is reported as such, not silently averaged.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

from conductor.benchmark.stats import fmt_count, fmt_mean


def main(run: str, benches: list[Path]) -> None:
    rows = defaultdict(list)       # route -> all its rows
    per_set = defaultdict(dict)    # route -> {set name: (right, n)}
    for b in benches:
        for f in sorted((b / "runs" / run).glob("repaired*/repair_scores.csv")):
            route = f.parent.name
            rs = list(csv.DictReader(open(f)))
            rows[route] += rs
            per_set[route][b.name] = (sum(r["outcome"] == "right" for r in rs), len(rs))
    names = [b.name for b in benches]
    for route in sorted(rows, key=lambda r: (-len(per_set[r]), r)):
        rs = rows[route]
        n = len(rs)
        right = sum(r["outcome"] == "right" for r in rs)
        person = sum(r["outcome"] == "left for a person" for r in rs)
        filled = sum(float(r["filled_occlusion_mm3"]) > 0 for r in rs)
        occl = sum(r["variant"].startswith("faint_occlusion") for r in rs)
        filled_occ = sum(float(r["filled_occlusion_mm3"]) > 0 for r in rs if r["variant"].startswith("faint_occlusion"))
        sets = "  ".join(f"{s}: {per_set[route][s][0]}/{per_set[route][s][1]}" if s in per_set[route] else f"{s}: -"
                         for s in names)
        print(f"\n{route}  ({n} cases over {len(per_set[route])} of {len(names)} sets)")
        print(f"  right            {fmt_count(right, n)}")
        print(f"  to a person      {fmt_count(person, n)}")
        print(f"  occlusions filled {fmt_count(filled_occ, occl)} occlusion cases  (any case: {filled})")
        if "ccdice_after" in rs[0]:
            print(f"  ccDice           {fmt_mean([float(r['ccdice_before']) for r in rs])} -> "
                  f"{fmt_mean([float(r['ccdice_after']) for r in rs])}")
            print(f"  Betti-0 error    {fmt_mean([abs(int(r['betti0_before']) - int(r['betti0_target'])) for r in rs], 2)} -> "
                  f"{fmt_mean([abs(int(r['betti0_after']) - int(r['betti0_target'])) for r in rs], 2)}")
        print(f"  right per set    {sets}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], [Path(p) for p in sys.argv[2:]])
