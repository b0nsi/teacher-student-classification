"""Recreates every figure from the files in results/ (run run_experiments.py and run_clusters.py first).

  python make_figures.py

Writes figures/fig1_map.png, fig2_stability.png, fig3_where_categories_land.png, fig4_agreement.png, fig5_confidence_flag.png
fig6_reading_more.png, fig7_category_flow.png, fig8_error_wheel.png and (if compare_routing.py has run) fig9_routing.png.
Needs only numpy and matplotlib.
"""
import collections
import csv
import json
import math
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("TSC_RESULTS", HERE / "results"))
FIGURES = Path(os.environ.get("TSC_FIGURES", HERE / "figures"))
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                     "xtick.color": "#555", "ytick.color": "#555", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
INK, MUTE = "#191919", "#666666"
# Okabe-Ito colours; marker shapes differ as well, so colour is never the only signal.
COLOUR = {"Money": "#0072B2", "Jobs and workplace": "#D55E00", "Health and safety": "#009E73", "Computing": "#CC79A7",
          "Public administration and services": "#E69F00", "Knowledge and culture": "#56B4E9"}
MARKER = {"Money": "o", "Jobs and workplace": "s", "Health and safety": "^", "Computing": "D",
          "Public administration and services": "P", "Knowledge and culture": "v"}
SHORT = {"Public administration and services": "Public administration"}
ORDER = ["Computing", "Knowledge and culture", "Money", "Health and safety", "Jobs and workplace", "Public administration and services"]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load():
    summary = json.loads((RESULTS / "pieces16" / "summary.json").read_text(encoding="utf-8"))
    more_path = RESULTS / "pieces64" / "summary.json"
    more = json.loads(more_path.read_text(encoding="utf-8")) if more_path.exists() else None
    clusters = json.loads((RESULTS / "clusters" / "summary.json").read_text(encoding="utf-8"))
    with open(RESULTS / "clusters" / "points.csv", encoding="utf-8", newline="") as f:
        points = list(csv.DictReader(f))
    return summary, more, clusters, points


def map_figure(points):
    x = np.array([float(p["x"]) for p in points])
    y = np.array([float(p["y"]) for p in points])
    cat = np.array([p["category"] for p in points])
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), ORDER):
        m = cat == c
        ax.scatter(x[~m], y[~m], s=9, c="#d4d4d4", linewidths=0)
        ax.scatter(x[m], y[m], s=22, c=COLOUR[c], marker=MARKER[c], linewidths=0, alpha=.9)
        ax.set_title(f"{SHORT.get(c, c)}  ({m.sum()})", loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    save(fig, "fig1_map")


def stability_figure(clusters):
    stab = {int(k): v for k, v in clusters["stability"].items()}
    limit = clusters["stable_threshold"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.axhspan(limit, 1.0, color="#e7f2ec", zorder=0)
    ax.axhline(limit, color="#2b8a5f", lw=1)
    ax.text(9.4, .985, "green band: found again in at least 75% of resamples", ha="right", va="top", fontsize=9, color="#1f6b49")
    for k, v in stab.items():
        ax.scatter([k] * len(v), v, s=34, c=["#2b8a5f" if j >= limit else "#999999" for j in v], zorder=3, linewidths=0)
    ax.set_xticks(sorted(stab))
    ax.set_xlabel("number of groups asked for")
    ax.set_ylabel("how reliably each group is found again")
    ax.set_ylim(.3, 1.0), ax.set_xlim(1.6, 9.5)
    for k in (2, 3):
        if all(j >= limit for j in stab[k]):
            ax.annotate(f"all {k} stable", (k + .12, max(stab[k]) - .005), ha="left", va="center", fontsize=9, color="#1f6b49",
                        fontweight="bold")
    ax.set_title("How reliably each text group is found again, by number of groups asked for", loc="left", fontsize=10.5,
                 color=INK, fontweight="bold")
    fig.text(0.0, -0.08, f"Each dot is one group. Documents were resampled 60 times and the groups re-found (k-means, {clusters['documents']} documents, no labels).",
             fontsize=9, color=MUTE)
    save(fig, "fig2_stability")


def landing_figure(points):
    cat = np.array([p["category"] for p in points])
    group = np.array([int(p["group_of_six"]) for p in points])
    total = collections.Counter(cat)
    share = {c: max(collections.Counter(group[cat == c]).values()) / total[c] for c in ORDER}
    order = sorted(ORDER, key=lambda c: share[c])
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, c in enumerate(order):
        ax.barh(i, share[c] * 100, color=COLOUR[c], height=.55)
        ax.text(share[c] * 100 + 1.2, i, f"{share[c] * 100:.0f}%", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT.get(c, c) for c in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the category's documents that fall in its single largest group (%)")
    ax.set_title("How much of each category lands in one text group (six groups, no labels)", loc="left", fontsize=10.5, color=INK,
                 fontweight="bold")
    fig.text(0.0, -0.1, f"Six groups found without labels, then compared with the large model's categories ({len(points)} documents).", fontsize=9,
             color=MUTE)
    save(fig, "fig3_where_categories_land")


def agreement_figure(summary):
    d, n, a = summary["development"], summary.get("new"), summary["all"]
    grey, blue = "#8a8a8a", "#1f4e8c"
    nd, na = d["student"]["n"], a["student"]["n"]
    rows = [("Hand-written keyword lists", d["keywords"], f"{nd} documents", grey),
            ("Nearest category centre (the small model)", d["student"], f"{nd} documents", blue),
            ("Logistic regression", d["logistic"], f"{nd} documents", blue)]
    if n:
        nn = n["student"]["n"]
        rows += [("Nearest category centre", n["student"], f"{nn} new documents", blue),
                 ("Logistic regression", n["logistic"], f"{nn} new documents", blue)]
    rows += [("Nearest category centre", a["student"], f"all {na}", blue),
             ("Logistic regression", a["logistic"], f"all {na}", blue),
             ("Logistic regression + three additions", a["logistic_plus"], f"all {na}", blue),
             ("Two steps (administration first)", a["two_step"], f"all {na}", blue)]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for i, (name, c, group, colour) in enumerate(rows[::-1]):
        ax.plot([c["low"], c["high"]], [i, i], color="#b7c4d9" if colour == blue else "#cfcfcf", lw=3.2, solid_capstyle="round", zorder=2)
        ax.scatter([c["pct"]], [i], s=60, c=colour, zorder=3)
        ax.text(c["high"] + .6, i, f"{c['pct']:.1f}%", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r[0]}\n({r[2]})" for r in rows[::-1]], fontsize=10)
    ax.set_xlim(min(c["low"] for _, c, _, _ in rows) - 3, 100), ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xlabel("agreement with the large model's labels (%)")
    ax.set_title("Agreement with the large model's labels, by method", loc="left", fontsize=11.5, color=INK, fontweight="bold", pad=10)
    fig.text(0.0, -0.03, "Dots: agreement; lines: 95% intervals. Source families in a test fold were never in training.\n"
             "'Three additions': the text the large model read, word counts and category descriptions.", fontsize=8.2, color=MUTE)
    save(fig, "fig4_agreement")


def flag_figure(summary):
    part = "new" if "new" in summary else "development"
    flag, whole = summary["flag"][part], summary[part]["student"]
    limit = summary["threshold"]
    bars = [(f"All answers\n({whole['n']}{' new' if part == 'new' else ''}\ndocuments)", whole["pct"], "#9aa7b8"),
            (f"Answers it was\nconfident about\n({flag['confident']['n']} documents)", flag["confident"]["pct"] if flag["confident"]["n"] else 0, "#1f6b49"),
            (f"Answers it was\nunsure about\n({flag['doubtful']['n']} documents)", flag["doubtful"]["pct"] if flag["doubtful"]["n"] else 0, "#c0392b")]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for i, (_, v, c) in enumerate(bars):
        ax.bar(i, v, color=c, width=.55)
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("agreement with the large model (%)")
    ax.set_title("How often the small model agreed with the large model", loc="left", fontsize=10.5, color=INK,
                 fontweight="bold")
    fig.text(0.0, -0.12, f"Confident = the gap between its closest and second-closest category is at least {limit:.2f} (a limit fixed in run_experiments.py).", fontsize=9, color=MUTE)
    save(fig, "fig5_confidence_flag")


def reading_more_figure(fewer, more):
    blue, orange = "#1f4e8c", "#D55E00"
    rows = []
    for part, label in (("development", f"{fewer['development']['student']['n']} documents"), ("new", f"{fewer['new']['student']['n'] if 'new' in fewer else 0} new documents"), ("all", f"all {fewer['all']['student']['n']}")):
        if part not in fewer:
            continue
        for model, name in (("student", "Nearest category centre"), ("logistic", "Logistic regression")):
            rows.append((f"{name}\n({label})", fewer[part][model], more[part][model]))
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for i, (name, a, b) in enumerate(rows[::-1]):
        for dy, c, marker, cell in ((-.13, blue, "o", a), (.13, orange, "s", b)):
            ax.plot([cell["low"], cell["high"]], [i + dy, i + dy], color=c, alpha=.35, lw=3, solid_capstyle="round", zorder=2)
            ax.scatter([cell["pct"]], [i + dy], s=46, c=c, marker=marker, zorder=3)
            ax.text(cell["high"] + .6, i + dy, f"{cell['pct']:.1f}%", va="center", fontsize=9, color=c, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=10)
    ax.set_xlim(68, 97), ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xlabel("agreement with the large model's labels (%)")
    ax.scatter([], [], c=blue, marker="o", label=f"up to {fewer['pieces']} pieces per document")
    ax.scatter([], [], c=orange, marker="s", label=f"up to {more['pieces']} pieces per document")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.set_title(f"Agreement when reading up to {fewer['pieces']} or up to {more['pieces']} pieces of each document", loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
    fig.text(0.0, -0.03, "Dots: agreement; lines: 95% intervals. Same documents, same folds; a piece is 1,000 characters spread from the start to the end.",
             fontsize=8.5, color=MUTE)
    save(fig, "fig6_reading_more")

def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, colour, alpha=.55):
    """A band from the vertical span (y0a, y0b) at x0 to (y1a, y1b) at x1, curved in between."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=colour, edgecolor="white", linewidth=.4, alpha=alpha, zorder=2))


def flow_figure(clusters):
    """Each category's documents (left) and the three stable text groups the algorithm found without labels (right)."""
    comp = clusters["composition"]["3"]
    groups = sorted(comp, key=lambda g: ORDER.index(max(comp[g], key=comp[g].get)))
    totals = {c: sum(comp[g][c] for g in groups) for c in ORDER}
    gtotals = {g: sum(comp[g].values()) for g in groups}
    n = sum(totals.values())
    gap = .035 * n
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    left, right, width = {}, {}, .035
    y = 0
    for c in ORDER:  # categories, top to bottom
        left[c] = (y, y + totals[c])
        y += totals[c] + gap
    top_left = y - gap
    y = 0
    span = top_left - gap * (len(groups) - 1)
    scale = span / n
    for g in groups:
        right[g] = (y, y + gtotals[g] * scale)
        y += gtotals[g] * scale + gap
    cur_left = {c: left[c][0] for c in ORDER}
    cur_right = {g: right[g][0] for g in groups}
    for c in ORDER:
        for g in groups:
            k = comp[g][c]
            if not k:
                continue
            h = k * scale
            ribbon(ax, width, top_left - cur_left[c], top_left - cur_left[c] - k, 1 - width, top_left - cur_right[g],
                   top_left - cur_right[g] - h, COLOUR[c])
            cur_left[c] += k
            cur_right[g] += h
    for c in ORDER:
        a, b = left[c]
        ax.add_patch(Rectangle((0, top_left - b), width, b - a, color=COLOUR[c], zorder=3))
        ax.text(-.015, top_left - (a + b) / 2, f"{SHORT.get(c, c)} ({totals[c]})", ha="right", va="center", fontsize=10, color=INK)
    for i, g in enumerate(groups):
        a, b = right[g]
        ax.add_patch(Rectangle((1 - width, top_left - b), width, b - a, color="#555555", zorder=3))
        top = sorted(comp[g].items(), key=lambda kv: -kv[1])[:4]
        mixed = top[0][1] / gtotals[g] < .45
        text = f"Group {chr(65 + i)}: {gtotals[g]} documents\n" + ("mixed: " if mixed else "mostly ") + ", ".join(
            f"{SHORT.get(c, c).split(' and ')[0].split(' (')[0]} {k}" for c, k in top[: (4 if mixed else 2)])
        ax.text(1 + .015, top_left - (a + b) / 2, text, ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(-.42, 1.5), ax.set_ylim(-gap, top_left + gap)
    ax.axis("off")
    ax.set_title("Categories (left) and the three groups found from the text alone (right)",
                 loc="left", x=-.42, fontsize=10.5, color=INK, fontweight="bold")
    fig.text(0.0, 0.02, f"Left: the large model's categories ({n} documents). Right: three groups found by k-means from the text alone, without category names.\nBand width = number of documents.", fontsize=8.8, color=MUTE)
    save(fig, "fig7_category_flow")


def wheel_figure():
    """Which categories the student confuses: every error on the new documents is a band between the two categories involved."""
    part = "new" if (RESULTS / "pieces16" / "new.csv").exists() else "development"
    with open(RESULTS / "pieces16" / f"{part}.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    errors = [r for r in rows if r["student"] != r["label"]]
    if not errors:
        return
    pairs = collections.Counter(tuple(sorted((r["label"], r["student"]), key=ORDER.index)) for r in errors)
    involved = {c: sum(n for p, n in pairs.items() if c in p) for c in ORDER}
    admin = "Public administration and services"
    total_ends = sum(involved.values())
    gap = 2 * math.pi * .02
    usable = 2 * math.pi - gap * len(ORDER)
    start, arcs, theta = {}, {}, math.pi / 2 + .5 * gap
    for c in ORDER:
        span = usable * involved[c] / total_ends
        arcs[c] = (theta, theta - span)
        start[c] = theta
        theta -= span + gap
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    R, r_in = 1.0, .93
    point = lambda t, r: (r * math.cos(t), r * math.sin(t))
    for c in ORDER:
        a, b = arcs[c]
        ts = np.linspace(a, b, 40)
        xs = [point(t, R) for t in ts] + [point(t, r_in) for t in ts[::-1]]
        ax.add_patch(PathPatch(MPath(xs + [xs[0]], [MPath.MOVETO] + [MPath.LINETO] * (len(xs) - 1) + [MPath.CLOSEPOLY]),
                               facecolor=COLOUR[c], edgecolor="none", zorder=3))
        mid = (a + b) / 2
        x, y = point(mid, 1.12)
        ax.text(x, y, f"{SHORT.get(c, c)}\n{involved[c]} errors", ha="center" if abs(math.cos(mid)) < .3 else ("left" if math.cos(mid) > 0 else "right"),
                va="center", fontsize=9.5, color=INK, fontweight="bold")
    cursor = dict(start)
    for (a_cat, b_cat), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        segs = []
        for c in (a_cat, b_cat):
            span = usable * n / total_ends
            segs.append((cursor[c], cursor[c] - span))
            cursor[c] -= span
        (a0, a1), (b0, b1) = segs
        verts = ([point(a0, r_in)] + [point(t, r_in) for t in np.linspace(a0, a1, 12)[1:]] + [(0, 0), point(b0, r_in)]
                 + [point(t, r_in) for t in np.linspace(b0, b1, 12)[1:]] + [(0, 0), point(a0, r_in), point(a0, r_in)])
        codes = ([MPath.MOVETO] + [MPath.LINETO] * 11 + [MPath.CURVE3, MPath.CURVE3] + [MPath.LINETO] * 11
                 + [MPath.CURVE3, MPath.CURVE3, MPath.CLOSEPOLY])
        colour = COLOUR[admin] if admin in (a_cat, b_cat) else "#9aa7b8"
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=colour, edgecolor="white", linewidth=.6, alpha=.6, zorder=2))
    with_admin = sum(n for p, n in pairs.items() if admin in p)
    ax.set_xlim(-1.6, 1.6), ax.set_ylim(-1.2, 1.25), ax.set_aspect("equal"), ax.axis("off")
    ax.set_title(f"{len(errors)} errors on {len(rows)} documents; {with_admin} involve Public administration", loc="left", x=-.1, fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.0, 0.02, f"Each band is a confusion between two categories on the {len(rows)} documents (band width = number of "
             "documents).\nOrange bands have Public administration on one side. Arc length = errors involving that category.", fontsize=8.8, color=MUTE)
    save(fig, "fig8_error_wheel")


def routing_figure():
    """Small model alone, small model with the doubtful cases passed to the large model, and the large model alone."""
    path = RESULTS / "routing.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    titles = {"second large model": "Checked against a second large model", "your own labels": "Checked against my own labels"}
    panels = [(titles.get(k, k), v.get("new") or v.get("all")) for k, v in data.items() if v.get("new") or v.get("all")]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.3), sharey=True, squeeze=False)
    colours = ["#9aa7b8", "#1f4e8c", "#1f6b49"]
    for ax, (title, d) in zip(axes[0], panels):
        n = d["n"]
        values = [100 * d["student"] / n, 100 * d["routed"] / n, 100 * d["large_model"] / n]
        labels = ["Small model\nalone", f"Small model, unsure\ncases passed on\n({int(100 * d['sent_on'] / n + 0.5)}% passed on)", "Large model\nalone"]
        for i, (v, c) in enumerate(zip(values, colours)):
            ax.bar(i, v, color=c, width=.6)
            ax.text(i, v + 1.5, f"{int(v + 0.5)}%", ha="center", fontsize=12, fontweight="bold", color=INK)
        ax.set_xticks(range(3)), ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 110)
        ax.set_title(f"{title}\n({n} documents)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    axes[0][0].set_ylabel("agreement (%)")
    fig.text(0.0, -0.04, "Scored against labels from someone other than the first large model. Small samples: a sign, not proof.",
             fontsize=8.8, color=MUTE)
    fig.tight_layout()
    save(fig, "fig9_routing")


def main():
    summary, more, clusters, points = load()
    map_figure(points)
    stability_figure(clusters)
    landing_figure(points)
    agreement_figure(summary)
    flag_figure(summary)
    if more:
        reading_more_figure(summary, more)
    flow_figure(clusters)
    wheel_figure()
    routing_figure()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
