"""Phase 8: check that a rerun reproduces stored results exactly.

Compares breaking_points.csv and clean_objects.csv of two run folders row by row (all columns,
order ignored). Exit code 1 if anything differs.
Usage: python scripts/19_compare_runs.py STORED_DIR RERUN_DIR
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

from murk.pipeline import read_csv


def rows(path: Path) -> collections.Counter:
    return collections.Counter(tuple(sorted(r.items())) for r in read_csv(path))


def main() -> None:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    ok = True
    for name in ("breaking_points.csv", "clean_objects.csv"):
        ra, rb = rows(a / name), rows(b / name)
        only_a, only_b = ra - rb, rb - ra
        same = sum((ra & rb).values())
        print(f"{name}: {sum(ra.values())} stored rows, {sum(rb.values())} rerun rows, "
              f"{same} identical, {sum(only_a.values())} only stored, "
              f"{sum(only_b.values())} only rerun")
        for r in list(only_a)[:5]:
            print("   only stored:", dict(r))
        for r in list(only_b)[:5]:
            print("   only rerun: ", dict(r))
        ok &= not only_a and not only_b
    print("MATCH" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
