"""Mine technique pairs confused on a dataset's train sentences.

A confusion: a sentence annotated with A where the run committed B but not A.
Pairs seen in at least --min-docs train documents are kept. The traces must come from
runs on the train split (for TRAM2 and CTI-HAL, the two --fold runs).

    python -m experiments.mine_hint_pairs --dataset tram \
        --trace <fold0>/traces_train.jsonl <fold1>/traces_train.jsonl --output pairs.json
"""
import argparse
import json
from collections import defaultdict

from cti2technique.config import PipelineConfig
from cti2technique.datasets import annoctr, cti_hal, tram
from cti2technique.datasets.common import normalize
from cti2technique.kb import parent_id
from cti2technique.kb import load_kb

CONTEXT_CHARS = 30   # characters of annotation context that must match around the mention


def annotations(root=annoctr.ROOT):
    """{doc: [(normalized mention with a little context, technique)]} for the train split."""
    by_doc = defaultdict(list)
    for ex in annoctr._links("train", root):
        match = annoctr.TECHNIQUE_LINK.search(ex.get("label_link", ""))
        if ex.get("entity_type") != "TECHNIQUE" or not match:
            continue
        left = normalize(ex.get("_context_left", ex.get("context_left", "")))[-CONTEXT_CHARS:]
        mention = normalize(ex.get("mention", ""))
        right = normalize(ex.get("_context_right", ex.get("context_right", "")))[:CONTEXT_CHARS]
        if mention:
            by_doc[ex["document"]].append(((left + " " + mention).strip(), (mention + " " + right).strip(),
                                           match.group(1)))
    return by_doc


def sentence_gold(dataset):
    """{(doc, normalized sentence): {technique}} for the train split of TRAM2 or CTI-HAL."""
    gold = defaultdict(set)
    if dataset == "tram":
        rows = tram._rows(tram.PATH)
        titles = tram._split_titles("train", rows)
        for r in rows:
            if r["doc_title"] in titles and r.get("labels"):
                gold[(r["doc_title"], normalize(r["sentence"]))].update(parent_id(t) for t in r["labels"])
    else:
        data = cti_hal._load(cti_hal.PATH)
        for doc in cti_hal._split_names("train", data):
            sentences = [normalize(s) for s in data["docs"][doc]]
            for phrase, tid in data["annotations"][doc]:
                phrase = normalize(phrase)
                match = next((s for s in sentences if phrase and phrase in s), None)
                if match is not None:
                    gold[(doc, match)].add(tid)
    return gold


def mine_sentences(trace_lines, gold):
    """Same as mine(), with gold given per (doc, sentence)."""
    pairs = defaultdict(set)
    for line in trace_lines:
        t = json.loads(line)
        g = gold.get((t["doc"], normalize(t["sentence"])), set())
        committed = set(t.get("committed") or [])
        for a in g - committed:
            for b in committed - g:
                pairs[frozenset((a, b))].add(t["doc"])
    return pairs


def mine(trace_lines, by_doc):
    """{frozenset(A, B): set of train documents where the confusion happened}."""
    pairs = defaultdict(set)
    for line in trace_lines:
        t = json.loads(line)
        sentence = normalize(t["sentence"])
        gold = {tid for with_left, with_right, tid in by_doc.get(t["doc"], [])
                if with_left in sentence or with_right in sentence}
        committed = set(t.get("committed") or [])
        for a in gold - committed:
            for b in committed - gold:
                pairs[frozenset((a, b))].add(t["doc"])
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="annoctr", choices=("annoctr", "tram", "cti_hal"))
    p.add_argument("--trace", required=True, nargs="+", help="traces jsonl of runs on the dataset's train split")
    p.add_argument("--min-docs", type=int, default=2)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    techniques = load_kb(PipelineConfig())["techniques"]
    lines = [line for path in args.trace for line in open(path) if line.strip()]
    if args.dataset == "annoctr":
        pairs = mine(lines, annotations())
    else:
        pairs = mine_sentences(lines, sentence_gold(args.dataset))
    kept = sorted(((sorted(pr), sorted(docs)) for pr, docs in pairs.items()
                   if len(docs) >= args.min_docs and all(t in techniques for t in pr)),
                  key=lambda x: (-len(x[1]), x[0]))
    with open(args.output, "w") as f:
        json.dump([{"pair": pr, "train_documents": docs} for pr, docs in kept], f, indent=1)
    print(f"{len(pairs)} confused pairs, {len(kept)} in at least {args.min_docs} train documents -> {args.output}")


if __name__ == "__main__":
    main()
