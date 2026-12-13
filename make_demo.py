"""Writes a small SYNTHETIC example (demo/) so you can check that the installation and the pipeline work before using your own files.

  python make_demo.py

The texts are generated from short word lists, and the labels are the categories the words came from. They are not real documents and
not labels from a large model, so the numbers they produce mean nothing about your task. Then run, for example:

  TSC_DATA=demo/data TSC_DOCUMENTS=demo/files TSC_WORK=demo/work TSC_RESULTS=demo/results TSC_FIGURES=demo/figures \\
      uv run python run_experiments.py
  (same variables)  uv run python run_clusters.py
  (same variables)  uv run python make_figures.py

On Windows PowerShell set the variables first, for example  $env:TSC_DATA = "demo/data".
"""
import csv
import random
from pathlib import Path

from common import CATEGORIES

HERE = Path(__file__).resolve().parent
DEMO = HERE / "demo"

WORDS = {
    "Money": "budget tax invoice payment bank revenue expenditure accounts finance income deficit audit loan interest fiscal".split(),
    "Jobs and workplace": "job vacancy recruitment employment career applicant salary contract interview staff hiring shift manager".split(),
    "Health and safety": "health safety hazard injury illness clinic vaccine fire risk symptoms hygiene emergency protection".split(),
    "Computing": "software network server algorithm protocol database code compiler internet data encryption processor memory".split(),
    "Public administration and services": "council government minutes regulation service committee policy municipality citizens permit board".split(),
    "Knowledge and culture": "history science theory museum novel painting poetry century theorem philosophy archive music".split(),
}
COMMON = "the report about with and for new local annual review plan during after between this that includes describes".split()


def make_text(rng, category, own=0.07, other=0.08):
    words = []
    others = [c for c in CATEGORIES if c != category]
    for _ in range(220):
        r = rng.random()
        if r < own:
            words.append(rng.choice(WORDS[category]))
        elif r < own + other:
            words.append(rng.choice(WORDS[rng.choice(others)]))
        else:
            words.append(rng.choice(COMMON))
    return " ".join(words) + "."


def main():
    rng = random.Random(7)
    (DEMO / "files").mkdir(parents=True, exist_ok=True)
    (DEMO / "data").mkdir(parents=True, exist_ok=True)
    docs, labels = [], []
    for ci, category in enumerate(CATEGORIES):
        for j in range(10):
            doc_id = f"demo{ci}{j:02d}"
            (DEMO / "files" / f"{doc_id}.txt").write_text(make_text(rng, category), encoding="utf-8")
            docs.append({"id": doc_id, "file": f"{doc_id}.txt", "family": f"source{ci}{j // 3}", "part": "new" if j >= 8 else "development"})
            labels.append({"id": doc_id, "label": category})
    with open(DEMO / "data" / "documents.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "file", "family", "part"])
        w.writeheader()
        w.writerows(docs)
    with open(DEMO / "data" / "labels.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "label"])
        w.writeheader()
        w.writerows(labels)
    print(f"wrote {len(docs)} synthetic documents to {DEMO}")


if __name__ == "__main__":
    main()
