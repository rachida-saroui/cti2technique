"""False positives per report and post-hoc abstention (Section 6), default Qwen3.8 runs.

Abstention rules act on each predicted (report, technique): the highest retrieval similarity
among the sentences that selected it, the number of those sentences, and the NLI entailment
score (from the NLI ablation run, which scores every selection; unscored selections are kept).

    python -m paper.precision    # writes paper/results/precision.csv and abstention.csv, and the figure
"""
import csv
import statistics
from collections import defaultdict

from cti2technique.kb import parent_id
from paper.common import DATASETS, NAMES, counts, load, pct, scores

RULES = {
    "Retrieval score": [0.0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
    "Supporting sentences": [1, 2, 3, 4, 5],
    "NLI score": [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99],
}
COLORS = {"Retrieval score": ("#2a78d6", "o"), "Supporting sentences": ("#eb6834", "s"), "NLI score": ("#1baf7a", "^")}


def pr(gold, pred):
    s = scores(counts(gold, pred, sorted(set(gold) | set(pred))))
    return pct(s["precision"]), pct(s["recall"]), pct(s["micro_f1"])


def features(run, nli):
    """Per rule, the value of each predicted (report, technique)."""
    score, support = defaultdict(float), defaultdict(int)
    for t in run["traces"]:
        cand = dict(t["candidates"])
        for tid in t["committed"]:
            key = (t["doc"], parent_id(tid))
            score[key] = max(score[key], cand.get(tid, 0.0))
        for p in {parent_id(x) for x in t["committed"]}:
            support[t["doc"], p] += 1
    entail = defaultdict(float)
    for t in nli["traces"]:
        for tid in t["selected"]:
            v = t["nli_scores"].get(tid)
            key = (t["doc"], parent_id(tid))
            entail[key] = max(entail[key], 1.0 if v is None else v)
    return {"Retrieval score": (score, run["gold"]), "Supporting sentences": (support, run["gold"]),
            "NLI score": (entail, nli["gold"])}


def per_report(run):
    fps = sorted(len(run["pred"][d] - run["gold"].get(d, set())) for d in run["pred"])
    length = defaultdict(int)
    for t in run["traces"]:
        length[t["doc"]] += 1
    docs = sorted(run["pred"])
    x = [length[d] for d in docs]
    y = [len(run["pred"][d] - run["gold"].get(d, set())) for d in docs]
    q = statistics.quantiles(fps, n=4)
    worst = sum(fps[-max(1, len(fps) // 5):]) / sum(fps)
    return {"fp_median": statistics.median(fps), "fp_q1": q[0], "fp_q3": q[2], "fp_max": fps[-1],
            "fp_per_10_sentences": round(statistics.median(10 * b / a for a, b in zip(x, y)), 2),
            "spearman_fp_length": round(spearman(x, y), 2), "fp_share_worst_20pct": pct(worst)}


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def plot(curves, defaults, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.55), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for rule, pts in curves[ds].items():
            color, marker = COLORS[rule]
            ax.plot([r for _, r in pts], [p for p, _ in pts], color=color, lw=1.0, marker=marker, ms=2.6,
                    label=rule, clip_on=False)
        p0, r0 = defaults[ds]
        ax.plot([r0], [p0], marker="*", color="#1f1f1e", ms=6, ls="none", zorder=5, label="Default")
        ax.set_title(NAMES[ds], fontsize=7, pad=2)
        ax.set_xlim(0, 100)
        ax.set_ylim(20, 90)
        ax.set_xticks([25, 50, 75])
        ax.grid(color="#e5e4df", lw=0.4)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(width=0.5, length=2, pad=1)
    axes[0].set_ylabel("Precision (%)", labelpad=1)
    axes[1].set_xlabel("Recall (%)", labelpad=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=5.6,
               handlelength=1.4, columnspacing=0.8, bbox_to_anchor=(0.53, 1.04))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.2, top=0.8, wspace=0.12)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})


def main(results="paper/results"):
    reports, points, curves, defaults = [], [], {}, {}
    for ds in DATASETS:
        run = load(f"runs/{ds}/qwen38/best", with_traces=True)
        nli = load(f"runs/{ds}/qwen38/ablations/nli", with_traces=True)
        reports.append({"dataset": NAMES[ds], **per_report(run)})
        p, r, _ = pr(run["gold"], run["pred"])
        defaults[ds] = (p, r)
        curves[ds] = {}
        for rule, (feat, gold) in features(run, nli).items():
            curves[ds][rule] = []
            for th in RULES[rule]:
                pred = defaultdict(set)
                for (d, tid), v in feat.items():
                    if v >= th:
                        pred[d].add(tid)
                p, r, f = pr(gold, pred)
                curves[ds][rule].append((p, r))
                points.append({"dataset": NAMES[ds], "rule": rule, "threshold": th,
                               "precision": p, "recall": r, "micro_f1": f})
    for name, rows in (("precision.csv", reports), ("abstention.csv", points)):
        with open(f"{results}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    plot(curves, defaults, f"{results}/abstention_pr.pdf")
    for r in reports:
        print(r)
    for r in points:
        if (r["rule"], r["threshold"]) in {("Supporting sentences", 2), ("NLI score", 0.9)}:
            print(r)


if __name__ == "__main__":
    main()
