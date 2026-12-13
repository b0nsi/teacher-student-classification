"""Two further checks on the student (nearest category centre, 16 pieces). Slow the first time (word vectors are embedded per split).

  python extra_checks.py

1. Learning curve: on the 341 development documents (5-fold, source families held out) the student is trained on a random subset of
   each fold's training documents of 50, 100, 150, 200 and all of them (3 random subsets each) and scored on the held-out fold.
2. Examples of the right kind: the student scored on the 134 new documents (a) trained on the 341 only, and (b) trained on the 341 plus the
   other new documents, in 5-fold cross-validation over the 134 with source families held out.
Writes results/extra_checks.json.
"""
import json
import random

import numpy as np

from common import RESULTS, SEED, grouped_folds, load_documents, n_development
from embed import Embedder, unit
from models import centre_scores, chunks, margin_of, prepare, top_words


def student(docs, labels, feats, emb, train, test):
    """Answers (category names) of the student trained on `train` and answering `test`."""
    from models import NAMES
    words = top_words([docs[i] for i in train + test], [docs[i] for i in train])
    need = sorted(set(train) | set(test))
    x = np.zeros((len(docs), feats["text_vec"][0].shape[0]))
    for i in need:
        w = words.get(docs[i].id, "")
        x[i] = unit(feats["text_vec"][i] + unit(emb.encode(chunks(w)).mean(axis=0))) if w else feats["text_vec"][i]
    scores = centre_scores(x, labels, feats["langs"], train, test)
    return [NAMES[int(r.argmax())] for r in scores], margin_of(scores)


def main():
    docs = load_documents()
    labels = [d.label for d in docs]
    emb = Embedder()
    feats = prepare(docs, emb, 16)
    out = {"learning_curve": {}, "new_documents": {}}
    nd = n_development(docs)
    folds = grouped_folds(docs[:nd], k=5, repeats=1, seed=SEED)
    smallest = min(len(t) for t, _ in folds)
    for size in [s for s in (50, 100, 150, 200) if s < smallest] + [0]:
        hits = []
        for rep in range(3):
            for train, test in folds:
                use = train if size == 0 or size >= len(train) else sorted(random.Random(SEED * 100 + rep).sample(train, size))
                answers, _ = student(docs, labels, feats, emb, use, test)
                hits += [a == labels[i] for a, i in zip(answers, test)]
        label = "all" if size == 0 else str(size)
        out["learning_curve"][label] = 100 * float(np.mean(hits))
        print(f"trained on {label if size else 'all (about ' + str(smallest) + ')'} documents: {100 * np.mean(hits):.1f}% agreement", flush=True)
    new = list(range(nd, len(docs)))
    if not new:
        (RESULTS / "extra_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return
    answers, _ = student(docs, labels, feats, emb, list(range(nd)), new)
    base = sum(a == labels[i] for a, i in zip(answers, new))
    hits = 0
    for train_new, test_new in grouped_folds([docs[i] for i in new], k=5, repeats=1, seed=SEED):
        train = list(range(nd)) + [new[j] for j in train_new]
        answers, _ = student(docs, labels, feats, emb, train, [new[j] for j in test_new])
        hits += sum(a == labels[new[j]] for a, j in zip(answers, test_new))
    out["new_documents"] = {"trained_on_development_only": [base, len(new)], "trained_on_development_plus_other_new": [hits, len(new)]}
    print(f"\n{len(new)} new documents: trained on the development documents only {base}/{len(new)} = {100 * base / len(new):.1f}%; "
          f"plus the other new ones {hits}/{len(new)} = {100 * hits / len(new):.1f}%")
    (RESULTS / "extra_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
