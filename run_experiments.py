"""Agreement of the small model and its comparison models with the large model's labels.

  python run_experiments.py [--pieces N] [development|new|all|summary ...]

--pieces N   the most text pieces (1,000 characters each, spread from the start to the end) embedded per document; default 16
development  the development documents, 5-fold cross-validation with whole source families held out
new          (only if documents.csv has "new" documents) trained on all development documents, scored once on the new ones
all          all documents, 5 repeats of 5-fold family-grouped cross-validation (per-document share right over the repeats)
summary      the numbers behind the figures, from the files the other steps wrote

With no step named, all four run. Per-document answers go to results/pieces<N>/*.csv and the summary to results/pieces<N>/summary.json.
Model ids: student, logistic, two_step, logistic_plus, keywords, commonest (see models.answer).
"""
import argparse
import csv
import json

import numpy as np

from common import RESULTS, SEED, grouped_folds, load_documents, n_development, wilson
from embed import Embedder
from models import answer, prepare

MODELS = ["student", "logistic", "two_step", "logistic_plus", "keywords", "commonest"]
CV_MODELS = ["student", "logistic", "two_step", "logistic_plus"]
THRESHOLD = 0.10  # margin below which the student's answer is called doubtful; fixed before any test
NAMES = {"student": "nearest category centre (the small model)", "logistic": "logistic regression", "two_step": "two steps",
         "logistic_plus": "logistic regression + three additions", "keywords": "keyword lists", "commonest": "commonest label"}


def folder(pieces):
    path = RESULTS / f"pieces{pieces}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write(out, name, docs, labels, per_model, margin):
    with open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", "label"] + list(per_model) + ["margin"])
        for i, d in enumerate(docs):
            w.writerow([d.id, d.family, labels[i]] + [per_model[m][i] for m in per_model] + [f"{margin[i]:.4f}"])


def development(out, docs, labels, feats, emb):
    nd = n_development(docs)
    sub = docs[:nd]
    answers = {m: [None] * nd for m in MODELS}
    margin = np.zeros(nd)
    for train, test in grouped_folds(sub, k=5, repeats=1, seed=SEED):
        got = answer(docs, labels, feats, emb, train, test)
        for m in MODELS:
            for pos, i in enumerate(test):
                answers[m][i] = got[m][pos]
        margin[test] = got["margin"]
    _write(out, "development", sub, labels[:nd], answers, margin)


def new(out, docs, labels, feats, emb):
    nd = n_development(docs)
    train, test = list(range(nd)), list(range(nd, len(docs)))
    if not test:
        print("no \"new\" documents in documents.csv: skipping the new-documents step")
        return
    got = answer(docs, labels, feats, emb, train, test)
    _write(out, "new", [docs[i] for i in test], [labels[i] for i in test], {m: got[m] for m in MODELS}, got["margin"])


def everything(out, docs, labels, feats, emb):
    n = len(docs)
    right = {m: np.zeros(n) for m in CV_MODELS}
    margin = np.zeros(n)
    folds = grouped_folds(docs, k=5, repeats=5, seed=SEED)
    for f, (train, test) in enumerate(folds):
        got = answer(docs, labels, feats, emb, train, test)
        for m in right:
            for pos, i in enumerate(test):
                right[m][i] += (got[m][pos] == labels[i]) / 5
        if f < 5:
            margin[test] = got["margin"]
        print(f"fold {f + 1}/{len(folds)}", flush=True)
    with open(out / "all.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "family", "label"] + list(right) + ["margin"])
        for i, d in enumerate(docs):
            w.writerow([d.id, d.family, labels[i]] + [f"{right[m][i]:.2f}" for m in right] + [f"{margin[i]:.4f}"])


def read_rows(out, name):
    with open(out / f"{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cell(agree, n):
    if n == 0:
        return {"agree": 0, "n": 0, "pct": float("nan"), "low": float("nan"), "high": float("nan")}
    lo, hi = wilson(round(agree), n)
    return {"agree": agree, "n": n, "pct": 100 * agree / n, "low": 100 * lo, "high": 100 * hi}


def summary(out, pieces):
    result = {"pieces": pieces, "threshold": THRESHOLD}
    parts = [p for p in ("development", "new") if (out / f"{p}.csv").exists()]
    for part in parts:
        rows = read_rows(out, part)
        result[part] = {m: cell(sum(r[m] == r["label"] for r in rows), len(rows)) for m in MODELS}
    rows = read_rows(out, "all")
    result["all"] = {m: cell(sum(float(r[m]) for r in rows), len(rows)) for m in CV_MODELS}
    flag = {}
    for part in parts:
        rows = read_rows(out, part)
        sure = [r for r in rows if float(r["margin"]) >= THRESHOLD]
        doubtful = [r for r in rows if float(r["margin"]) < THRESHOLD]
        s_ok = sum(r["student"] == r["label"] for r in sure)
        d_ok = sum(r["student"] == r["label"] for r in doubtful)
        flag[part] = {"confident": cell(s_ok, len(sure)), "doubtful": cell(d_ok, len(doubtful)),
                      "share_sent_on": len(doubtful) / len(rows), "agreement_if_sent_on": (s_ok + len(doubtful)) / len(rows)}
    result["flag"] = flag
    (out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\n#### up to {pieces} pieces per document")
    for part in parts + ["all"]:
        print(f"\n== {part}")
        for m, c in result[part].items():
            print(f"  {NAMES[m]:<42} {c['pct']:5.1f}%  ({c['low']:.1f} to {c['high']:.1f})  {c['agree']:.0f}/{c['n']}")
    for part, c in flag.items():
        print(f"\n== confidence flag, {part}: confident {c['confident']['agree']:.0f}/{c['confident']['n']} = {c['confident']['pct']:.1f}%; "
              f"doubtful {c['doubtful']['agree']:.0f}/{c['doubtful']['n']}" + (f" = {c['doubtful']['pct']:.1f}%" if c['doubtful']['n'] else "") + "; "
              f"sent on {100 * c['share_sent_on']:.1f}% -> {100 * c["agreement_if_sent_on"]:.1f}% if the large model then agreed on every one sent on (a calculation, not a result)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pieces", type=int, default=16)
    parser.add_argument("steps", nargs="*", choices=["development", "new", "all", "summary"])
    args = parser.parse_args()
    steps = args.steps or ["development", "new", "all", "summary"]
    out = folder(args.pieces)
    if set(steps) - {"summary"}:
        docs = load_documents()
        labels = [d.label for d in docs]
        emb = Embedder()
        feats = prepare(docs, emb, args.pieces)
        print(f"{sum(len(p) for p in feats['pieces'])} pieces embedded for {len(docs)} documents (up to {args.pieces} each)", flush=True)
        for step in steps:
            {"development": development, "new": new, "all": everything}.get(step, lambda *a: None)(out, docs, labels, feats, emb)
    if "summary" in steps:
        summary(out, args.pieces)


if __name__ == "__main__":
    main()
