"""Blinded review of 100 errors of the default Qwen3.8 runs (Section 6).

sample: a stratified sample (seed 0) of 60 false positives and 40 false negatives whose
annotated evidence is found in the processed sentences. Every item asks the same question:
does the sentence, read in its context, describe the adversary using technique X? Judges see
only items.jsonl, not whether X was predicted or annotated (key.jsonl).
summary: agreement between the two judges' labels and what they say about each error type.

    python -m paper.error_review sample     # writes items.jsonl and key.jsonl
    python -m paper.error_review summary    # needs judge_a.jsonl and judge_b.jsonl
"""
import json
import random
import sys
from collections import Counter, defaultdict

from cti2technique.datasets.common import normalize
from paper.errors import annotations, context_lines, load_run

N_FP = {"annoctr": 20, "tram": 20, "cti_hal": 20}
N_FN = {"annoctr": 14, "tram": 13, "cti_hal": 13}


def passage(rows, idx):
    t = rows[idx]
    ctx = context_lines(t)
    if not ctx:
        lo, hi = max(0, idx - 2), min(len(rows), idx + 3)
        ctx = [r["sentence"] for r in rows[lo:hi]]
    return {"target": t["sentence"], "context": ctx}


OUT = "paper/results/error_review"


def sample(out=OUT):
    rng = random.Random(0)
    items, key = [], []
    for ds in N_FP:
        pred, gold, kb, trs = load_run(f"runs/{ds}/qwen38/best")
        by_doc = defaultdict(list)
        for t in trs:
            by_doc[t["doc"]].append(t)
        for d in by_doc:
            by_doc[d].sort(key=lambda t: t["sentence_index"])
        golds = {d: set(g["techniques"]) for d, g in gold.items()}

        fps = sorted((d, t) for d in pred for t in set(pred[d]) - golds.get(d, set()) if golds.get(d))
        for d, tid in rng.sample(fps, N_FP[ds]):
            rows = by_doc[d]
            hits = [i for i, r in enumerate(rows) if tid in [c.split(".")[0] for c in r["committed"]]]
            i = rng.choice(hits)
            items.append({"passage": passage(rows, i), "technique": tid})
            key.append({"dataset": ds, "doc": d, "technique": tid, "error": "FP",
                        "supporting_sentences": len(hits), "reasoning": rows[i].get("reasoning", ""),
                        "selected_at_sentence": rows[i]["committed"]})

        evidence = defaultdict(list)
        for d, tid, text in annotations(ds):
            evidence[d, tid].append(text)
        fns = sorted((d, t) for d in golds for t in golds[d] - set(pred.get(d, [])) if t in kb)
        picked = 0
        for d, tid in rng.sample(fns, len(fns)):
            rows = by_doc[d]
            hosts = []
            for text in evidence[d, tid]:
                h = [i for i, r in enumerate(rows) if normalize(text) and normalize(text) in normalize(r["sentence"])]
                if len(h) == 1:
                    hosts.append(h[0])
            if not hosts:
                continue  # evidence not located: no passage to show
            i = rng.choice(hosts)
            items.append({"passage": passage(rows, i), "technique": tid})
            key.append({"dataset": ds, "doc": d, "technique": tid, "error": "FN",
                        "in_candidates": tid in dict(rows[i]["candidates"]),
                        "selected_at_sentence": rows[i]["committed"], "reasoning": rows[i].get("reasoning", "")})
            picked += 1
            if picked == N_FN[ds]:
                break

    kb_all = load_run("runs/annoctr/qwen38/best")[2]
    order = list(range(len(items)))
    rng.shuffle(order)
    with open(f"{out}/items.jsonl", "w") as f, open(f"{out}/key.jsonl", "w") as g:
        for n, i in enumerate(order, 1):
            tid = items[i]["technique"]
            item = {"id": n, "technique": tid, "technique_name": kb_all[tid]["name"],
                    "technique_description": kb_all[tid]["desc"], **items[i]["passage"]}
            f.write(json.dumps(item) + "\n")
            g.write(json.dumps({"id": n, **key[i]}) + "\n")
    print(f"{len(items)} items", {e: sum(k['error'] == e for k in key) for e in ("FP", "FN")})


LABELS = ["yes", "ambiguous", "no"]


def read(path):
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def kappa(a, b, weights=None):
    n = len(a)
    idx = {l: i for i, l in enumerate(LABELS)}
    w = weights or (lambda i, j: 0.0 if i == j else 1.0)
    obs = sum(w(idx[x], idx[y]) for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    exp = sum(w(idx[x], idx[y]) * pa[x] * pb[y] for x in LABELS for y in LABELS) / n ** 2
    return 1 - obs / exp


def summary(root=OUT):
    key = read(f"{root}/key.jsonl")
    ja, jb = read(f"{root}/judge_a.jsonl"), read(f"{root}/judge_b.jsonl")
    ids = sorted(key)
    a, b = [ja[i]["label"] for i in ids], [jb[i]["label"] for i in ids]
    agree = sum(x == y for x, y in zip(a, b))
    print(f"items {len(ids)}; exact agreement {agree}/{len(ids)}; Cohen kappa {kappa(a, b):.2f}; "
          f"linear-weighted kappa {kappa(a, b, lambda i, j: abs(i - j) / 2):.2f}")
    print("confusion (rows judge A, cols judge B):", {x: {y: sum(1 for p, q in zip(a, b) if p == x and q == y)
                                                       for y in LABELS} for x in LABELS})

    def consensus(i):
        x, y = ja[i]["label"], jb[i]["label"]
        return x if x == y else "disagree"

    for err in ["FP", "FN"]:
        print(f"\n{err}: technique described in the passage?")
        for ds in ["annoctr", "tram", "cti_hal", None]:
            sel = [i for i in ids if key[i]["error"] == err and (ds is None or key[i]["dataset"] == ds)]
            c = Counter(consensus(i) for i in sel)
            ca, cb = Counter(ja[i]["label"] for i in sel), Counter(jb[i]["label"] for i in sel)
            print(f"  {ds or 'all':<8} n={len(sel):3d} consensus " + " ".join(f"{l} {c[l]}" for l in LABELS + ["disagree"])
                  + "  | A " + " ".join(f"{l} {ca[l]}" for l in LABELS) + " | B " + " ".join(f"{l} {cb[l]}" for l in LABELS))
    fn = [i for i in ids if key[i]["error"] == "FN"]
    for flag in [True, False]:
        sel = [i for i in fn if key[i]["in_candidates"] == flag]
        print(f"  FN with gold {'among' if flag else 'not among'} the sentence's candidates: n={len(sel)} "
              + str(Counter(consensus(i) for i in sel)))



if __name__ == "__main__":
    {"sample": sample, "summary": summary}[sys.argv[1]]()
