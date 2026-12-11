"""Sentence-level scores of a finished TRAM2 run.

Scores (document, sentence, technique) triples; sentences are matched by normalized text.
Gold sentences the pipeline skipped (metadata, under 5 words) count as misses.

    python -m experiments.analysis.sentence_level --run-dir runs/tram/qwen38/best
"""
import argparse
import json
import os
from collections import defaultdict

from cti2technique.artifacts import read_jsonl
from cti2technique.datasets import tram
from cti2technique.datasets.common import normalize
from cti2technique.kb import parent_id
from cti2technique.metrics import micro_prf


def gold_sentences(split="test", path=tram.PATH):
    """{(doc, normalized sentence): {technique}} for the labeled sentences of the split."""
    rows = tram._rows(path)
    titles = tram._split_titles(split, rows)
    gold = defaultdict(set)
    for r in rows:
        if r["doc_title"] in titles and r.get("labels"):
            gold[(r["doc_title"], normalize(r["sentence"]))].update(parent_id(t) for t in r["labels"])
    return gold


def evaluate_run(traces, gold):
    predicted, candidates, processed = defaultdict(set), defaultdict(set), set()
    for t in traces:
        key = (t["doc"], normalize(t["sentence"]))
        processed.add(key)
        predicted[key].update(t.get("committed") or [])
        candidates[key].update(tid for tid, _ in t.get("candidates") or [])

    # The sentence-level problem is scored as one "document" per sentence.
    as_docs = lambda sets: {f"{d}\n{s}": {"techniques": sorted(v)} for (d, s), v in sets.items()}
    precision, recall, f1 = micro_prf(as_docs(gold), {k: v["techniques"] for k, v in as_docs(predicted).items()})

    doc_gold = defaultdict(set)
    for (doc, _), tids in gold.items():
        doc_gold[doc] |= tids
    false_positives = [(key, tid) for key, tids in predicted.items() for tid in tids - gold.get(key, set())]
    misplaced = sum(tid in doc_gold[key[0]] for key, tid in false_positives)
    gold_triples = [(key, tid) for key, tids in gold.items() for tid in tids]
    return {
        "sentence_level": {"precision": precision, "recall": recall, "f1": f1},
        "gold_triples": len(gold_triples),
        "gold_triples_on_unprocessed_sentences": sum(key not in processed for key, _ in gold_triples),
        "retrieval_ceiling": sum(tid in candidates[key] for key, tid in gold_triples) / len(gold_triples),
        "false_positives": len(false_positives),
        "false_positives_right_technique_wrong_sentence": misplaced,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", default="test")
    args = p.parse_args()
    traces = read_jsonl(os.path.join(args.run_dir, f"traces_{args.split}.jsonl"))
    result = evaluate_run(traces, gold_sentences(args.split))
    with open(os.path.join(args.run_dir, f"metrics_{args.split}.json")) as f:
        result["document_level"] = {k: v for k, v in json.load(f).items() if k in ("precision", "recall", "micro_f1")}
    with open(os.path.join(args.run_dir, "sentence_level.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
