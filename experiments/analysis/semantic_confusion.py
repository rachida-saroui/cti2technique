"""Are the false positives of a run semantically close to a gold technique of the same document?

Compares the ATTACK-BERT cosine between each false positive and its nearest gold technique with
two baselines: the same technique against another document's gold, and the candidates the LLM
did not select in the same sentences. 95% intervals by bootstrap over documents.

    python -m experiments.analysis.semantic_confusion --run-dir runs/annoctr/qwen38/best
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

from cti2technique.artifacts import read_jsonl

TOP_N = 15


def load_run(run_dir, split):
    def read(name):
        with open(os.path.join(run_dir, name)) as f:
            return json.load(f)
    predictions = read(f"predictions_{split}.json")
    gold = read("gold_snapshot.json")[split]
    techniques = read("kb_snapshot.json")["techniques"]
    traces = read_jsonl(os.path.join(run_dir, f"traces_{split}.jsonl"))
    return predictions, gold, techniques, traces


def technique_embeddings(techniques, model_name, device):
    from sentence_transformers import SentenceTransformer
    ids = sorted(techniques)
    texts = [f"{techniques[t]['name']}: {techniques[t]['desc'][:400]}" for t in ids]
    vectors = SentenceTransformer(model_name, device=device).encode(texts, normalize_embeddings=True)
    return dict(zip(ids, vectors))


def nearest(tid, others, emb):
    """(nearest technique, cosine) among `others`."""
    return max(((g, float(emb[tid] @ emb[g])) for g in others), key=lambda x: x[1])


def embedded_gold(gold, emb):
    return {doc: [t for t in v.get("techniques", []) if t in emb] for doc, v in gold.items()}


def false_positives(predictions, gold, gold_emb, emb):
    """Document-level FPs in documents with embedded gold: (doc, fp, nearest gold, cosine)."""
    records, n_tp, n_fp_no_gold = [], 0, 0
    for doc, predicted in predictions.items():
        gold_set = set(gold.get(doc, {}).get("techniques", []))
        for tid in predicted:
            if tid not in emb:
                continue
            if tid in gold_set:
                n_tp += 1
            elif not gold_emb.get(doc):
                n_fp_no_gold += 1
            else:
                g, sim = nearest(tid, gold_emb[doc], emb)
                records.append((doc, tid, g, sim))
    return records, n_tp, n_fp_no_gold


def other_doc_baseline(records, gold_emb, emb, n_draws, rng):
    """Per FP: mean nearest-gold cosine of the same technique against other documents' gold.
    Like a real FP, the technique is never part of the gold set it is scored against, so only
    documents where it is not gold are drawn. Returns (per-FP mean, all draws)."""
    per_fp, draws = [], []
    for doc, tid, _, _ in records:
        others = [d for d, g in gold_emb.items() if d != doc and g and tid not in g]
        sims = [nearest(tid, gold_emb[others[rng.integers(len(others))]], emb)[1] for _ in range(n_draws)]
        per_fp.append(float(np.mean(sims)))
        draws.extend(sims)
    return np.array(per_fp), np.array(draws)


def rejected_candidate_baseline(traces, gold, gold_emb, emb):
    """{doc: [nearest-gold cosine]} for non-gold candidates the LLM did not select, in sentences
    that committed at least one FP."""
    by_doc = defaultdict(list)
    for tr in traces:
        doc = tr["doc"]
        if not gold_emb.get(doc):
            continue
        gold_set = set(gold[doc]["techniques"])
        committed = set(tr.get("committed") or [])
        if not committed - gold_set:
            continue
        selected = set(tr.get("selected") or [])
        for tid, _ in tr.get("candidates") or []:
            if tid in emb and tid not in gold_set and tid not in selected:
                by_doc[doc].append(nearest(tid, gold_emb[doc], emb)[1])
    return by_doc


def gold_to_gold(gold_emb, emb):
    """Each gold technique's cosine to the nearest other gold technique in its document."""
    return np.array([nearest(g, [x for x in gs if x != g], emb)[1]
                     for gs in gold_emb.values() if len(gs) > 1 for g in gs])


def doc_bootstrap(fp_by_doc, base_by_doc, n_boot, rng, paired):
    """95% interval of mean(FP) - mean(baseline), resampling documents with replacement.
    paired: base_by_doc holds one baseline value per FP (same order) instead of its own sample."""
    docs = sorted(fp_by_doc)
    gaps = []
    for _ in range(n_boot):
        sample = [docs[i] for i in rng.integers(0, len(docs), len(docs))]
        fp = [v for d in sample for v in fp_by_doc[d]]
        base = [v for d in sample for v in base_by_doc.get(d, [])]
        if fp and base:
            gaps.append(np.mean(np.subtract(fp, base)) if paired else np.mean(fp) - np.mean(base))
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def title_for(results):
    lines = []
    for label, r in results.items():
        lo, hi = r["ci95"]
        verdict = "closer to gold" if lo > 0 else ("farther from gold" if hi < 0 else "no clear difference")
        lines.append(f"vs {label}: {verdict} ({r['gap']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}])")
    return "False positives " + "\n".join(lines)


def plot(fp_sims, other_draws, rejected_sims, g2g, results, run_name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150)
    bins = np.linspace(-0.2, 1.0, 49)
    ax.hist(other_draws, bins=bins, density=True, alpha=0.45, color="#9aa5b1",
            label=f"Same FP technique vs another doc's gold\nmean={other_draws.mean():.3f}")
    ax.hist(rejected_sims, bins=bins, density=True, alpha=0.45, color="#6c9bd2",
            label=f"Rejected candidates in FP sentences (n={len(rejected_sims)})\nmean={rejected_sims.mean():.3f}")
    ax.hist(fp_sims, bins=bins, density=True, alpha=0.65, color="#d1495b",
            label=f"FP $\\to$ nearest gold (n={len(fp_sims)})\nmean={fp_sims.mean():.3f}")
    ax.hist(g2g, bins=bins, density=True, histtype="step", color="#333333", linestyle=":",
            label=f"Reference: gold $\\to$ nearest other gold\nmean={g2g.mean():.3f}")
    ax.axvline(fp_sims.mean(), color="#8c1d2b", linestyle="--", linewidth=1)
    ax.set_xlabel("ATTACK-BERT cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title(f"{title_for(results)}\n({run_name}; intervals resample documents)", fontsize=8.5)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="a finished run directory")
    ap.add_argument("--split", default="test")
    ap.add_argument("--embedding-model", default="basel/ATTACK-BERT")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-prefix", default=None, help="default: <run-dir>/semantic_confusion")
    ap.add_argument("--n-other-doc-draws", type=int, default=50,
                    help="other documents drawn per FP for the other-doc gold baseline")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    predictions, gold, techniques, traces = load_run(args.run_dir, args.split)
    names = {tid: t.get("name", tid) for tid, t in techniques.items()}
    out_prefix = args.out_prefix or os.path.join(args.run_dir, "semantic_confusion")
    rng = np.random.default_rng(args.seed)

    emb = technique_embeddings(techniques, args.embedding_model, args.device)
    print(f"{len(emb)} techniques")
    gold_emb = embedded_gold(gold, emb)

    records, n_tp, n_fp_no_gold = false_positives(predictions, gold, gold_emb, emb)
    fp_sims = np.array([r[3] for r in records])
    print(f"TP={n_tp}  FP(with gold in doc)={len(records)}  FP(no gold in doc, not analysed)={n_fp_no_gold}")

    other_per_fp, other_draws = other_doc_baseline(records, gold_emb, emb, args.n_other_doc_draws, rng)
    rejected_by_doc = rejected_candidate_baseline(traces, gold, gold_emb, emb)
    rejected_sims = np.array([v for vs in rejected_by_doc.values() for v in vs])
    g2g = gold_to_gold(gold_emb, emb)

    fp_by_doc, other_by_doc = defaultdict(list), defaultdict(list)
    for (doc, _, _, sim), base in zip(records, other_per_fp):
        fp_by_doc[doc].append(sim)
        other_by_doc[doc].append(base)

    results = {
        "another doc's gold": {
            "baseline_mean": float(other_per_fp.mean()),
            "gap": float(fp_sims.mean() - other_per_fp.mean()),
            "ci95": doc_bootstrap(fp_by_doc, other_by_doc, args.n_bootstrap, rng, paired=True),
        },
        "rejected candidates": {
            "baseline_mean": float(rejected_sims.mean()),
            "n_baseline": int(len(rejected_sims)),
            "gap": float(fp_sims.mean() - rejected_sims.mean()),
            "ci95": doc_bootstrap(fp_by_doc, rejected_by_doc, args.n_bootstrap, rng, paired=False),
        },
    }

    print(f"FP -> nearest gold cosine:          mean={fp_sims.mean():.3f} median={np.median(fp_sims):.3f}")
    for label, r in results.items():
        lo, hi = r["ci95"]
        print(f"Baseline, {label + ':':<22} mean={r['baseline_mean']:.3f}  "
              f"gap={r['gap']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"Reference, gold -> nearest other gold: mean={g2g.mean():.3f}")

    top = sorted(records, key=lambda r: -r[3])[:TOP_N]
    print(f"\nTop {TOP_N} closest FP <-> gold confusions:")
    for doc, fp_tid, gold_tid, sim in top:
        print(f"  {sim:.3f}  {fp_tid} ({names.get(fp_tid, fp_tid)})  <->  "
              f"{gold_tid} ({names.get(gold_tid, gold_tid)})  [{doc[:40]}]")

    run_name = os.path.basename(os.path.normpath(args.run_dir))
    plot(fp_sims, other_draws, rejected_sims, g2g, results, run_name, f"{out_prefix}.png")
    with open(f"{out_prefix}.json", "w") as f:
        json.dump({
            "run_dir": args.run_dir,
            "split": args.split,
            "embedding_model": args.embedding_model,
            "n_techniques": len(emb),
            "n_fp": len(records),
            "n_tp": n_tp,
            "n_fp_no_gold_in_doc": n_fp_no_gold,
            "fp_sim_mean": float(fp_sims.mean()),
            "fp_sim_median": float(np.median(fp_sims)),
            "baselines": results,
            "reference_gold_to_gold_mean": float(g2g.mean()),
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "top_confusions": [
                {"doc": d, "fp_tid": fp, "fp_name": names.get(fp, fp),
                 "gold_tid": g, "gold_name": names.get(g, g), "sim": s}
                for d, fp, g, s in top
            ],
        }, f, indent=2)
    print(f"\nSaved {out_prefix}.png and {out_prefix}.json")


if __name__ == "__main__":
    main()
