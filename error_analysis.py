"""Where does the student go wrong? Needs results/pieces16 (run_experiments.py first).

  python error_analysis.py [PIECES]
"""
import collections
import sys

from common import ADMIN
from run_experiments import folder, read_rows


def main():
    pieces = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    for part in ("development", "new"):
        if not (folder(pieces) / f"{part}.csv").exists():
            continue
        rows = read_rows(folder(pieces), part)
        errors = [r for r in rows if r["student"] != r["label"]]
        if not errors:
            print(f"\n== {part}: no errors")
            continue
        admin = [r for r in errors if ADMIN in (r["student"], r["label"])]
        others = collections.Counter((r["student"] if r["label"] == ADMIN else r["label"]) for r in admin)
        pairs = collections.Counter(tuple(sorted((r["label"], r["student"]))) for r in errors)
        print(f"\n== {part}: {len(errors)} errors in {len(rows)} documents; {len(admin)} ({100 * len(admin) / len(errors):.0f}%) have "
              f"'{ADMIN}' on one side")
        print("  against: " + ", ".join(f"{c} {n}" for c, n in others.most_common()))
        print("  commonest pairs: " + "; ".join(f"{a} / {b}: {n}" for (a, b), n in pairs.most_common(3)))


if __name__ == "__main__":
    main()
