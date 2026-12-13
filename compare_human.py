"""How often do the large model and the small model agree with a person's own labels on a sample?

  python compare_human.py [PIECES]

Optional: data/human_labels.csv (id,label), labels you made yourself for a sample of your documents. Needs results/pieces<N>
(run_experiments.py first): the student's answers there come from cross-validation or from a model that never saw the document.
Reports, on the labelled sample: the large model's agreement with you, the student's agreement with you, and the student's
agreement with the large model on the same documents.
"""
import csv
import sys

from common import DATA, wilson
from run_experiments import folder, read_rows


def main():
    pieces = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    path = DATA / "human_labels.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: this step needs your own labels for a sample of documents (id,label)")
    with open(path, encoding="utf-8", newline="") as f:
        human = {r["id"]: r["label"].strip() for r in csv.DictReader(f)}
    rows = [r for part in ("development", "new") if (folder(pieces) / f"{part}.csv").exists() for r in read_rows(folder(pieces), part)]
    mine = [r for r in rows if r["id"] in human]
    if not mine:
        raise SystemExit("none of the ids in human_labels.csv appear in the results")
    n = len(mine)
    show = lambda k: f"{k}/{n} = {100 * k / n:.1f}% ({100 * wilson(k, n)[0]:.1f} to {100 * wilson(k, n)[1]:.1f})"
    teacher = sum(r["label"] == human[r["id"]] for r in mine)
    student = sum(r["student"] == human[r["id"]] for r in mine)
    both = sum(r["student"] == r["label"] for r in mine)
    print(f"{n} documents labelled by you (up to {pieces} pieces per document)")
    print(f"  large model agrees with you:        {show(teacher)}")
    print(f"  small model (student) agrees with you: {show(student)}")
    print(f"  student agrees with the large model on the same documents: {show(both)}")
    print(f"  the student is right where the large model is wrong on {sum(r['student'] == human[r['id']] and r['label'] != human[r['id']] for r in mine)}, "
          f"and wrong where the large model is right on {sum(r['student'] != human[r['id']] and r['label'] == human[r['id']] for r in mine)}")


if __name__ == "__main__":
    main()
