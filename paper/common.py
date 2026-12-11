"""Loading finished runs and document-level bootstrap intervals, shared by the paper scripts."""
import json
import os
import random

from cti2technique.artifacts import read_jsonl

RUNS = "runs"
DATASETS = ["annoctr", "tram", "cti_hal"]
MODELS = ["qwen38", "gemma4", "foundationsec"]
NAMES = {"annoctr": "AnnoCTR", "tram": "TRAM2", "cti_hal": "CTI-HAL", "dsc": "DSC",
         "qwen38": "Qwen3.8", "gemma4": "Gemma 4", "foundationsec": "Foundation-Sec", "llama8b": "Llama-3.1-8B"}
B = 2000


def run_dir(dataset, model, name, root=RUNS):
    return os.path.join(root, dataset, model, name)


def _json(path):
    with open(path) as f:
        return json.load(f)


def traces(path):
    """Sentence traces of a run; the released runs store them gzipped."""
    return read_jsonl(path)


def load(path, split="test", with_traces=False):
    run = {
        "gold": {d: set(v["techniques"]) for d, v in _json(f"{path}/gold_snapshot.json")[split].items()},
        "pred": {d: set(v) for d, v in _json(f"{path}/predictions_{split}.json").items()},
        "kb": _json(f"{path}/kb_snapshot.json")["techniques"],
        "metrics": _json(f"{path}/metrics_{split}.json"),
        "manifest": _json(f"{path}/run_manifest.json"),
        "path": path,
    }
    if with_traces:
        run["traces"] = traces(f"{path}/traces_{split}.jsonl")
    return run


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def counts(gold, pred, docs):
    return [(len(gold.get(d, set()) & pred.get(d, set())), len(pred.get(d, set()) - gold.get(d, set())),
             len(gold.get(d, set()) - pred.get(d, set()))) for d in docs]


def scores(c):
    tp, fp, fn = (sum(x[i] for x in c) for i in range(3))
    p, r, f = prf(tp, fp, fn)
    # SoK's per-document F1: a document with neither gold nor prediction scores 1
    per_doc = [(1.0, 1.0, 1.0) if not (a or b or e) else prf(a, b, e) for a, b, e in c]
    return dict(precision=p, recall=r, micro_f1=f, macro_f1=sum(x[2] for x in per_doc) / len(per_doc),
                tp=tp, fp=fp, fn=fn, docs=len(c))


def evaluate(gold, pred, docs=None, seed=0):
    """Scores with 95% percentile intervals from resampling documents."""
    docs = sorted(docs if docs is not None else set(gold) | set(pred))
    c = counts(gold, pred, docs)
    s = scores(c)
    rng = random.Random(seed)
    micro, macro = [], []
    for _ in range(B):
        t = scores([c[rng.randrange(len(c))] for _ in c])
        micro.append(t["micro_f1"])
        macro.append(t["macro_f1"])
    micro.sort()
    macro.sort()
    lo, hi = int(0.025 * B), int(0.975 * B) - 1
    s.update(micro_lo=micro[lo], micro_hi=micro[hi], macro_lo=macro[lo], macro_hi=macro[hi])
    return s


def paired(a, b, seed=0):
    """95% interval of b - a (micro and macro F1), resampling the same documents for both."""
    docs = sorted(set(a["gold"]) | set(a["pred"]))
    ca, cb = counts(a["gold"], a["pred"], docs), counts(b["gold"], b["pred"], docs)
    rng = random.Random(seed)
    dm, dM = [], []
    for _ in range(B):
        idx = [rng.randrange(len(docs)) for _ in docs]
        sa, sb = scores([ca[i] for i in idx]), scores([cb[i] for i in idx])
        dm.append(sb["micro_f1"] - sa["micro_f1"])
        dM.append(sb["macro_f1"] - sa["macro_f1"])
    dm.sort()
    dM.sort()
    lo, hi = int(0.025 * B), int(0.975 * B) - 1
    return dm[lo], dm[hi], dM[lo], dM[hi]


def restrict(sets, labels):
    return {d: v & labels for d, v in sets.items()}


def pct(x):
    return round(100 * x, 1)
