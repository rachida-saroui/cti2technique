"""Error analysis of the default Qwen3.8 runs (Section 6 of the paper).

    python -m paper.errors [--runs runs]

False positives: compared with the gold techniques of their report (ATTACK-BERT similarity
>= 0.5 and shared tactic), against two baselines scored on the same gold: the candidates the
model rejected in the sentences that produced a false positive, and random non-gold
Enterprise techniques. False negatives: the pipeline stage where each gold technique was lost,
found by locating its annotated evidence among the processed sentences.
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np

from cti2technique.datasets.common import normalize
from experiments.analysis.semantic_confusion import (doc_bootstrap, embedded_gold, false_positives,
                                                      rejected_candidate_baseline, technique_embeddings)
from paper.common import DATASETS, NAMES, traces

ANNOTATIONS = {"annoctr": "data/anno-ctr-lrec-coling-2024/AnnoCTR/linking_mitre_only/test.jsonl",
               "tram": "data/tram2/multi_label.json",
               "cti_hal": "data/cti_hal.json"}
FP_CATEGORIES = ["close_same_tactic", "same_tactic_only", "close_other_tactic", "neither"]
FN_CATEGORIES = ["not_in_kb", "evidence_not_located", "selection_miss", "neighbour_only", "retrieval_miss"]


def load_run(path):
    with open(f"{path}/predictions_test.json") as f:
        pred = json.load(f)
    with open(f"{path}/gold_snapshot.json") as f:
        gold = json.load(f)["test"]
    with open(f"{path}/kb_snapshot.json") as f:
        kb = json.load(f)["techniques"]
    return pred, gold, kb, traces(f"{path}/traces_test.jsonl")


def share(items):
    c = Counter(items)
    return {k: round(100 * c[k] / len(items), 1) for k in FP_CATEGORIES}


def false_positive_categories(pred, gold, kb, trace_list, emb, rng):
    tactics = lambda t: set(kb.get(t, {}).get("tactic_ids", []))
    cos = lambda a, b: float(emb[a] @ emb[b])
    g_emb = {d: [t for t in v["techniques"] if t in emb] for d, v in gold.items()}
    g_set = {d: set(v["techniques"]) for d, v in gold.items()}

    def category(t, g, threshold=0.5):
        if any(cos(t, x) >= threshold and tactics(t) & tactics(x) for x in g):
            return "close_same_tactic"
        if any(tactics(t) & tactics(x) for x in g):
            return "same_tactic_only"
        if any(cos(t, x) >= threshold for x in g):
            return "close_other_tactic"
        return "neither"

    fps = [(d, t) for d, p in pred.items() for t in p if t not in g_set.get(d, set()) and t in emb]
    with_gold = [(d, t) for d, t in fps if g_emb.get(d)]
    out = {"fps": len(with_gold), "fps_in_reports_without_gold": len(fps) - len(with_gold),
           "fns": sum(len(g_set[d] - set(pred.get(d, []))) for d in gold),
           "false_positives": share([category(t, g_emb[d]) for d, t in with_gold])}
    for threshold in (0.4, 0.6):
        out[f"false_positives_at_{threshold}"] = share([category(t, g_emb[d], threshold) for d, t in with_gold])

    # the same technique against another report's gold; drawn first so the chance draws match the paper
    docs = [d for d in g_emb if g_emb[d]]
    other = []
    for d, t in with_gold:
        pool = [o for o in docs if o != d and t not in g_set[o]]
        other += [category(t, g_emb[pool[rng.integers(len(pool))]]) for _ in range(50)]
    out["other_report_gold"] = share(other)

    # chance: a random Enterprise technique that is not gold for the report, 50 per false positive
    every = sorted(emb)
    chance = []
    for d, _ in with_gold:
        pool = [x for x in every if x not in g_set[d]]
        chance += [category(pool[rng.integers(len(pool))], g_emb[d]) for _ in range(50)]
    out["chance"] = share(chance)

    rejected = []
    for tr in trace_list:
        d = tr["doc"]
        if not g_emb.get(d) or not set(tr.get("committed") or []) - g_set[d]:
            continue
        selected = set(tr.get("selected") or [])
        rejected += [category(t, g_emb[d]) for t, _ in tr.get("candidates") or []
                     if t in emb and t not in g_set[d] and t not in selected]
    out["rejected_candidates"] = share(rejected)
    return out


def similarity_gap(pred, gold, trace_list, emb):
    """Mean similarity to the nearest gold technique: false positives minus rejected candidates."""
    g_emb = embedded_gold(gold, emb)
    records, _, _ = false_positives(pred, gold, g_emb, emb)
    fp_by_doc = defaultdict(list)
    for doc, _, _, sim in records:
        fp_by_doc[doc].append(sim)
    rej_by_doc = rejected_candidate_baseline(trace_list, gold, g_emb, emb)
    fp = np.mean([r[3] for r in records])
    rej = np.mean([v for vs in rej_by_doc.values() for v in vs])
    lo, hi = doc_bootstrap(fp_by_doc, rej_by_doc, 2000, np.random.default_rng(0), paired=False)
    return {"gap": round(float(fp - rej), 3), "ci": [round(float(lo), 3), round(float(hi), 3)]}


def annotations(dataset):
    """[(doc, technique, evidence text)] of the test annotations."""
    out = []
    with open(ANNOTATIONS[dataset]) as f:
        if dataset == "annoctr":
            for line in f:
                ex = json.loads(line) if line.strip() else {}
                m = re.search(r"/techniques/(T\d{4})", ex.get("label_link", ""))
                if not m:
                    continue
                parts = (ex.get("_context_left", ex.get("context_left", "")), ex.get("mention", ""),
                         ex.get("_context_right", ex.get("context_right", "")))
                # the underscore contexts keep their boundary spaces
                text = "".join(parts) if "_context_left" in ex and "_context_right" in ex else " ".join(parts)
                out.append((ex["document"], m[1], text))
        elif dataset == "tram":
            for r in json.load(f):
                out += [(r["doc_title"], t, r["sentence"]) for t in sorted({x.split(".")[0] for x in r.get("labels", [])})]
        else:
            for doc, items in json.load(f)["annotations"].items():
                out += [(doc, tid.split(".")[0], text) for text, tid in items]
    return out


def context_lines(trace):
    prompt = (trace.get("calls") or [{}])[-1].get("prompt", "")
    marker = "SURROUNDING CONTEXT (>>> marks the target sentence):\n"
    if marker not in prompt:
        return []
    lines = []
    for line in prompt.split(marker, 1)[1].splitlines():
        if not line.startswith("  "):
            break
        lines.append(re.sub(r"^\s*>>>\s?", "", line).strip())
    return lines


def false_negative_stages(pred, gold, kb, trace_list, dataset):
    """First applicable stage for each missed gold technique; evidence must match exactly one
    processed sentence (case and whitespace normalized)."""
    contains = lambda needle, text: bool(normalize(needle)) and normalize(needle) in normalize(text)
    by_doc = defaultdict(list)
    for t in trace_list:
        by_doc[t["doc"]].append(t)
    evidence = defaultdict(list)
    for doc, tid, text in annotations(dataset):
        evidence[doc, tid].append(text)
    stages = Counter()
    for doc in sorted(gold):
        rows = sorted(by_doc[doc], key=lambda t: t["sentence_index"])
        for tid in sorted(set(gold[doc]["techniques"]) - set(pred.get(doc, []))):
            if tid not in kb:
                stages["not_in_kb"] += 1
                continue
            targets, located = set(), []
            for text in evidence[doc, tid]:
                hosts = [t["sentence_index"] for t in rows if contains(text, t["sentence"])]
                if len(hosts) == 1:
                    targets.update(hosts)
                    located.append(text)
            if not targets:
                stages["evidence_not_located"] += 1
            elif any(tid in dict(t.get("candidates") or []) for t in rows if t["sentence_index"] in targets):
                stages["selection_miss"] += 1
            elif any(t["sentence_index"] not in targets and tid in dict(t.get("candidates") or [])
                     and any(contains(text, line) for text in located for line in context_lines(t)) for t in rows):
                stages["neighbour_only"] += 1
            else:
                stages["retrieval_miss"] += 1
    return {k: stages[k] for k in FN_CATEGORIES}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    rng = np.random.default_rng(0)  # one generator across the three datasets, in this order
    emb = None
    for ds in DATASETS:
        pred, gold, kb, trace_list = load_run(f"{args.runs}/{ds}/qwen38/best")
        if emb is None:
            emb = technique_embeddings(kb, "basel/ATTACK-BERT", "cpu")
        result = false_positive_categories(pred, gold, kb, trace_list, emb, rng)
        result["similarity_gap_vs_rejected"] = similarity_gap(pred, gold, trace_list, emb)
        result["false_negatives"] = false_negative_stages(pred, gold, kb, trace_list, ds)
        print(f"== {NAMES[ds]}")
        for k, v in result.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
