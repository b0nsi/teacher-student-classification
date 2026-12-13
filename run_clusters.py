"""Clustering without labels: how well do groups found in the text alone match the six categories?

  python run_clusters.py

Each document is one vector (its text pieces averaged, the language mean removed, unit length); no category is given to the
algorithm. For 2 to 12 groups (k-means, 20 starts, fixed seed) it records the silhouette and the adjusted Rand index against the
large model's categories. For 2 to 9 groups it resamples the documents 60 times, re-finds the groups and scores each group by how
well its best match is recovered (mean Jaccard overlap); a group at or above 0.75 is called stable. Also, at six groups, the adjusted Rand index and each
category's largest-group share for k-means and for Ward hierarchical clustering, and a two-dimensional map (first two principal components). Writes results/clusters/summary.json and results/clusters/points.csv.
"""
import csv
import json

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

from common import MAX_PIECES, RESULTS, SEED, detect_language, load_documents, spread
from embed import PREFIX, Embedder, unit
from models import _unit_rows, remove_language_mean

STABLE = 0.75


def text_vectors(docs, emb):
    return np.vstack([unit(emb.encode([PREFIX + p for p in spread(d.text, MAX_PIECES)]).sum(axis=0)) for d in docs])


def stability(x, k, resamples=60, seed=SEED):
    """Per group: the mean over resamples of its best Jaccard match among the groups re-found on a bootstrap sample."""
    base = KMeans(k, n_init=20, random_state=seed).fit_predict(x)
    rng = np.random.default_rng(seed)
    jac = np.zeros((resamples, k))
    for r in range(resamples):
        idx = np.unique(rng.integers(0, len(x), len(x)))
        lab = KMeans(k, n_init=5, random_state=int(rng.integers(1 << 30))).fit_predict(x[idx])
        for c in range(k):
            a = set(idx[base[idx] == c])
            if a:
                jac[r, c] = max(len(a & set(idx[lab == d])) / len(a | set(idx[lab == d])) for d in range(k))
    return base, jac.mean(axis=0)


def main():
    docs = load_documents()
    labels = [d.label for d in docs]
    raw = text_vectors(docs, Embedder())
    langs = [detect_language(d.text) for d in docs]
    x, _ = remove_language_mean(raw, langs, raw[:1], langs[:1])
    x = _unit_rows(x)
    categories = sorted(set(labels))
    y = np.array([categories.index(c) for c in labels])
    fit = {}
    for k in range(2, 13):
        lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(x)
        fit[k] = {"silhouette": float(silhouette_score(x, lab)), "adjusted_rand": float(adjusted_rand_score(labels, lab))}
        print(f"k={k}: silhouette {fit[k]['silhouette']:.3f}, adjusted Rand {fit[k]['adjusted_rand']:.3f}", flush=True)
    stable, composition = {}, {}
    for k in range(2, 10):
        base, jac = stability(x, k)
        stable[k] = [float(j) for j in jac]
        if k in (2, 3):
            composition[k] = {int(c): {cat: int(sum(1 for i in range(len(docs)) if base[i] == c and labels[i] == cat)) for cat in categories}
                              for c in range(k)}
        print(f"k={k}: stability {[round(float(j), 2) for j in jac]}, stable groups {int((jac >= STABLE).sum())}", flush=True)
    km6 = KMeans(6, n_init=20, random_state=SEED).fit_predict(x)
    ward6 = AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(x)
    six = {}
    for name, lab in (("kmeans", km6), ("ward", ward6)):
        share = {}
        for cat in categories:
            counts = [int(sum(1 for i in range(len(docs)) if lab[i] == g and labels[i] == cat)) for g in range(6)]
            share[cat] = {"documents": sum(counts), "in_largest_group": max(counts), "largest_group": int(np.argmax(counts)),
                          "percent": 100 * max(counts) / max(1, sum(counts))}
        six[name] = {"adjusted_rand": float(adjusted_rand_score(labels, lab)), "by_category": share,
                     "composition": {int(g): {cat: int(sum(1 for i in range(len(docs)) if lab[i] == g and labels[i] == cat)) for cat in categories}
                                     for g in range(6)}}
        print(name, "six groups: adjusted Rand", round(six[name]["adjusted_rand"], 3),
              {c: round(v["percent"]) for c, v in share.items()}, flush=True)
    pca = PCA(2, random_state=0).fit(x)
    z = pca.transform(x)
    out = RESULTS / "clusters"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"fit": fit, "stability": stable, "composition": composition, "six_groups": six, "categories": categories,
                   "silhouette_of_categories": float(silhouette_score(x, y)), "pca_variance": pca.explained_variance_ratio_.tolist(),
                   "stable_threshold": STABLE, "documents": len(docs)}, f, indent=1)
    sil = silhouette_samples(x, y)
    with open(out / "points.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "category", "group_of_six", "ward_group_of_six", "category_silhouette"])
        for i, d in enumerate(docs):
            w.writerow([d.id, f"{z[i, 0]:.5f}", f"{z[i, 1]:.5f}", labels[i], int(km6[i]), int(ward6[i]), f"{sil[i]:.4f}"])


if __name__ == "__main__":
    main()
