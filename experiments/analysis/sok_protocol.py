"""Score AnnoCTR runs exactly as Büchel et al. score their open-set Table 13.

Gold: their bosch_test.json, labels filtered to their 118 technique IDs (parent level).
Predictions: unrestricted, so sub-technique answers count as false positives.
F1 per document (1 when both sets are empty), averaged over their 34 test documents.

    python -m experiments.analysis.sok_protocol PATH/TO/bosch_test.json RUN_DIR [RUN_DIR ...]
"""
import json
import random
import sys
from itertools import chain

import pandas as pd

from cti2technique.datasets import annoctr
from paper.common import B, pct


def sok_gold(path):
    data = pd.read_json(path)
    docs = data.groupby("document").agg({"labels": lambda x: list(set(chain.from_iterable(x)))}).reset_index()
    labels = annoctr.closed_set_vocabulary()
    return {r.document: {t for t in r.labels if t in labels} for r in docs.itertuples()}


def f1(pred, gold):
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main(gold_path, run_dirs):
    gold = sok_gold(gold_path)
    for path in run_dirs:
        with open(f"{path}/predictions_test.json") as f:
            pred = {d: set(v) for d, v in json.load(f).items()}
        scores = [f1(pred.get(d, set()), gold[d]) for d in gold]
        rng = random.Random(0)
        boot = sorted(sum(scores[rng.randrange(len(scores))] for _ in scores) / len(scores) for _ in range(B))
        subs = sum(1 for v in pred.values() for t in v if "." in t)
        total = sum(len(v) for v in pred.values())
        print(f"{path}: F1 {pct(sum(scores) / len(scores))} [{pct(boot[int(0.025 * B)])}, "
              f"{pct(boot[int(0.975 * B) - 1])}], {len(gold)} docs, {subs} of {total} predictions are sub-techniques")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
