"""Does reading more of each document help? Compares two runs of run_experiments.py, document by document.

  python compare_pieces.py [FEWER MORE]        default: 16 64

For each model and evaluation: agreement with the large model for both settings, the paired difference in points, a 95% interval
that resamples whole source families (documents from one source are not independent), and for the single-answer evaluations an exact
McNemar p-value. Also how many text pieces each setting embeds, and the student's confidence flag under both.
A difference counts as a gain only if it is 3 points or more and its interval excludes zero.
"""
import csv
import sys
from math import comb

import numpy as np

from common import SEED, load_documents, spread
from run_experiments import CV_MODELS, MODELS, NAMES, folder, read_rows

GAIN_POINTS = 3.0


def family_bootstrap(diff, groups, resamples=5000, seed=SEED):
    """Mean of per-document differences with a 95% interval, resampling whole families."""
    fams = sorted(set(groups))
    pos = {f: k for k, f in enumerate(fams)}
    sums, counts = np.zeros(len(fams)), np.zeros(len(fams))
    for x, g in zip(diff, groups):
        sums[pos[g]] += x
        counts[pos[g]] += 1
    pick = np.random.default_rng(seed).integers(0, len(fams), size=(resamples, len(fams)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(better, worse):
    n = better + worse
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(better, worse) + 1)) / 2 ** n)


def scores(rows, model, single):
    if single:
        return np.array([float(r[model] == r["label"]) for r in rows])
    return np.array([float(r[model]) for r in rows])


def main():
    fewer, more = (int(a) for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (16, 64)
    a_dir, b_dir = folder(fewer), folder(more)
    docs = load_documents()
    print(f"text pieces embedded: {sum(len(spread(d.text, fewer)) for d in docs)} with up to {fewer} per document, "
          f"{sum(len(spread(d.text, more)) for d in docs)} with up to {more} "
          f"({sum(len(spread(d.text, more)) for d in docs) / sum(len(spread(d.text, fewer)) for d in docs):.2f} times as many)")
    chars = sum(len(d.text) for d in docs)
    for k in (fewer, more):
        print(f"  share of the text covered with up to {k} pieces: "
              f"{100 * sum(min(len(d.text), len(spread(d.text, k)) * 1000) for d in docs) / chars:.1f}%")
    gains = []
    present = lambda p: (a_dir / f"{p}.csv").exists() and (b_dir / f"{p}.csv").exists()
    for part, models, single in (("development", MODELS, True), ("new", MODELS, True), ("all", CV_MODELS, False)):
        if not present(part):
            continue
        ra, rb = read_rows(a_dir, part), read_rows(b_dir, part)
        assert [r["id"] for r in ra] == [r["id"] for r in rb]
        groups = [r["family"] for r in ra]
        print(f"\n== {part} ({len(ra)} documents): agreement with the large model, {fewer} pieces -> {more} pieces")
        for m in models:
            sa, sb = scores(ra, m, single), scores(rb, m, single)
            mean, lo, hi = family_bootstrap(sb - sa, groups)
            line = f"  {NAMES[m]:<42} {100 * sa.mean():5.1f}% -> {100 * sb.mean():5.1f}%  difference {100 * mean:+5.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"
            if single:
                line += f"  better {int(((sb == 1) & (sa == 0)).sum())}, worse {int(((sb == 0) & (sa == 1)).sum())}, " \
                        f"McNemar p = {mcnemar_exact(int(((sb == 1) & (sa == 0)).sum()), int(((sb == 0) & (sa == 1)).sum())):.2f}"
            print(line)
            if m in CV_MODELS and 100 * mean >= GAIN_POINTS and lo > 0:
                gains.append((part, m))
    print(f"\nrule (a gain is {GAIN_POINTS:.0f} points or more with an interval excluding zero): "
          f"{'GAIN in ' + ', '.join(f'{p}/{m}' for p, m in gains) if gains else 'no model gains from reading more'}")
    for part in [p for p in ("development", "new") if present(p)]:
        print(f"\n== student's confidence flag on the {part} documents")
        for k, d in ((fewer, a_dir), (more, b_dir)):
            rows = read_rows(d, part)
            sure = [r for r in rows if float(r["margin"]) >= 0.10]
            doubt = [r for r in rows if float(r["margin"]) < 0.10]
            ok = lambda rs: sum(r["student"] == r["label"] for r in rs)
            pct = lambda rs: f"{100 * ok(rs) / len(rs):.1f}%" if rs else "n/a"
            print(f"  {k:>3} pieces: confident {ok(sure)}/{len(sure)} = {pct(sure)}, doubtful {ok(doubt)}/{len(doubt)} = {pct(doubt)}")


if __name__ == "__main__":
    main()
