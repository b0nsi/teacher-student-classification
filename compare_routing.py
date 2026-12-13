"""Does routing work? Student alone, large model alone, and the routed system, against labels that are independent of the large model.

  python compare_routing.py [PIECES]

Routed = the student's answer when it is confident (margin at or above the limit in run_experiments.py), the large model's label
when it is doubtful. The large model's label here is the one in data/labels.csv. The reference must not be that same label, so each
reference set is a different labeller:
  data/second_labels.csv   a second large model's labels (id,label), on a sample
  data/human_labels.csv    your own labels (id,label), on a sample
Needs results/pieces<N> (run_experiments.py first). Writes results/routing.json (used by make_figures.py). Reports, per reference set and on the documents it covers: agreement with the
reference of the student alone, the large model alone, and the routed system, and the share of documents sent on.
"""
import csv
import json
import sys

from common import DATA, RESULTS, wilson
from run_experiments import THRESHOLD, folder, read_rows


def read_labels(name):
    path = DATA / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return {r["id"]: r["label"].strip() for r in csv.DictReader(f)}


def show(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"


def main():
    pieces = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    parts = {p: read_rows(folder(pieces), p) for p in ("development", "new") if (folder(pieces) / f"{p}.csv").exists()}
    references = [("second large model", read_labels("second_labels.csv")), ("your own labels", read_labels("human_labels.csv"))]
    out = {}
    for name, ref in references:
        if ref is None:
            continue
        for scope, rows in list(parts.items()) + [("all", [r for rs in parts.values() for r in rs])]:
            mine = [r for r in rows if r["id"] in ref]
            if not mine:
                continue
            n = len(mine)
            sure = lambda r: float(r["margin"]) >= THRESHOLD
            student = sum(r["student"] == ref[r["id"]] for r in mine)
            teacher = sum(r["label"] == ref[r["id"]] for r in mine)
            routed = sum((r["student"] if sure(r) else r["label"]) == ref[r["id"]] for r in mine)
            sent = sum(not sure(r) for r in mine)
            out.setdefault(name, {})[scope] = {"n": n, "student": student, "large_model": teacher, "routed": routed, "sent_on": sent}
            print(f"\n== reference: {name}; {scope} documents it covers ({n})")
            print(f"  student alone:     {show(student, n)}")
            print(f"  large model alone: {show(teacher, n)}")
            print(f"  routed:            {show(routed, n)}   (sends {sent}/{n} = {100 * sent / n:.1f}% on)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "routing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
