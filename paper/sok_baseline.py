"""Büchel et al.'s prompts with the same LLM (Section 5.3).

Their RAG prompts, run with Qwen3.8 through experiments/sok_baseline.py, are scored like our
pipeline: answers parsed with their extract_mitre_ids, folded to parent techniques, document
level, our full gold, no label filter. Paired document bootstrap against our runs. Also prints
how far the Llama-3.1-8B reproduction is from their Table 9.

Needs their generation code (SOK_DIR, default data/sok/generation) for the parser and the
AnnoCTR document order.

    python -m paper.sok_baseline
"""
import os
import re

import pandas as pd

from cti2technique.datasets import annoctr
from experiments import sok_baseline as sok
from paper.common import evaluate, load, paired, pct

RUNS = "runs/sok_prompt"
TABLE9 = {("annoctr", "raw"): 30.3, ("annoctr", "fsp"): 26.4, ("annoctr", "rag"): 35.9, ("annoctr", "rag_fsp"): 34.6,
          ("tram", "raw"): 49.2, ("tram", "fsp"): 46.2, ("tram", "rag"): 54.1, ("tram", "rag_fsp"): 53.2}


def squash(s):
    return re.sub(r"\W+", "", s).lower()


def annoctr_names():
    """Büchel et al. number the AnnoCTR test reports by position; match each to ours by its text."""
    df = pd.read_json(os.path.join(sok.SOK_DIR, sok.DATASETS["annoctr"]))
    ours = {d: [squash(s) for s in ss if len(s) > 40] for d, ss in annoctr.load_docs("test").items()}
    out = {}
    for i, row in df.iterrows():
        text = squash(row["cti_report"])
        hit = [d for d, ss in ours.items() if sum(s in text for s in ss) > 0.5 * len(ss)]
        out[f"annoctr_{i}"] = hit[0] if len(hit) == 1 else f"unmatched_{i}"
    assert len(set(out.values())) == len(out), out
    return out


def sok_predictions(out, ds, method, table, names):
    import json
    resp = {}
    with sok.read(os.path.join(out, f"responses_{ds}_{method}.jsonl")) as f:
        for r in map(json.loads, f):
            resp[r["doc"], r["i"]] = r["response"]
    pred = {}
    for d, sentences, _ in sok.load_docs(ds):
        text = "".join(resp[d, j] for j, s in enumerate(sentences) if s != "")
        doc = names[d] if names else d
        pred[doc] = {sok.parent(t) for t in sok.llm_response.extract_mitre_ids(table, text) if t.startswith("T")}
    return pred


def main():
    table = sok.mitre_table()
    names = {"annoctr": annoctr_names(), "tram": None}
    print("RAG prompts of Büchel et al. with Qwen3.8, open-set micro-F1 against our full gold")
    for ds in ("annoctr", "tram"):
        ours = {name: load(f"runs/{ds}/qwen38/{name}") for name in ("best", "examples_others")}
        gold = ours["best"]["gold"]
        for label, out in (("label list in the prompt", f"{RUNS}/qwen38"), ("no label list", f"{RUNS}/qwen38_open")):
            pred = sok_predictions(out, ds, "rag", table, names[ds])
            base = {"gold": gold, "pred": {d: pred.get(d, set()) for d in gold}}
            s = evaluate(gold, base["pred"])
            line = f"  {ds:8} RAG, {label:25} micro {pct(s['micro_f1']):5}"
            if label == "no label list":
                for name, run in ours.items():
                    lo, hi, _, _ = paired(base, run)
                    line += f" | ours ({name}) {pct(evaluate(gold, run['pred'])['micro_f1'])} [{pct(lo):+.1f}, {pct(hi):+.1f}]"
            print(line)

    print("\nLlama-3.1-8B through the same harness vs their Table 9 (their scoring, by_id)")
    scores = pd.read_csv(f"{RUNS}/llama31/scores_sok.csv")
    scores = scores[(scores.level == "sok") & (scores.parse == "by_id")]
    for r in scores.itertuples():
        ref = TABLE9[r.dataset, r.method]
        print(f"  {r.dataset:8} {r.method:8} ours {r.f1:5} Table 9 {ref:5} gap {r.f1 - ref:+.1f}")


if __name__ == "__main__":
    main()
