"""How often two large models label the same document alike (data/second_labels.csv against data/labels.csv). Optional: needs a second set of labels from another model."""
import collections
import csv

from common import DATA, wilson


def read(name):
    if not (DATA / name).exists():
        raise SystemExit(f"{DATA / name} is missing: this step needs a second set of labels (id,label) from another large model")
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return {r["id"]: r["label"] for r in csv.DictReader(f)}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    first, second = read("labels.csv"), read("second_labels.csv")
    ids = sorted(i for i in second if i in first)
    a, b = [first[i] for i in ids], [second[i] for i in ids]
    k = sum(x == y for x, y in zip(a, b))
    lo, hi = wilson(k, len(ids))
    print(f"{len(ids)} documents labelled by both: {k} alike = {100 * k / len(ids):.1f}% ({100 * lo:.1f} to {100 * hi:.1f}), kappa {kappa(a, b):.2f}")
    for pair, n in collections.Counter(tuple(sorted((x, y))) for x, y in zip(a, b) if x != y).most_common():
        print(f"  {n} x {pair[0]} / {pair[1]}")


if __name__ == "__main__":
    main()
