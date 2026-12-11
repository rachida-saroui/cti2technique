"""Simple baseline, prompt rules and sensitivity runs (Section 5.4), Qwen3.8, test sets.

Every row changes one thing in the default configuration (runs/<dataset>/qwen38/best) and is
compared with it by paired document bootstrap. "Retrieval only" uses no LLM: the top-ranked
candidate of each sentence is kept when its similarity is at least 0.7 (threshold chosen on
AnnoCTR dev), taken from the default run's traces.

    python -m paper.sensitivity            # writes paper/results/sensitivity.csv
"""
import csv
import os

from cti2technique.kb import parent_id
from paper.common import DATASETS, NAMES, evaluate, load, paired, pct

ROWS = [
    ("Default, second run", "ablations/default"),
    ("Retrieval only, no LLM", None),
    ("Simple baseline", "sensitivity/simple_baseline"),
    ("No selection rules", "ablations/no_prompt_rules"),
    ("Without the cardinality rule", "ablations/drop_cardinality"),
    ("Without the active-adversary rule", "ablations/drop_active"),
    ("Without the reconnaissance rule", "ablations/drop_recon"),
    ("5 candidates", "sensitivity/k5"),
    ("10 candidates", "sensitivity/k10"),
    ("30 candidates", "sensitivity/k30"),
    ("No scores in the prompt", "sensitivity/hide_scores"),
    ("No matching-vector bonus", "sensitivity/no_score_bonus"),
    ("0 indexed examples per technique", "sensitivity/examples0"),
    ("5 indexed examples per technique", "sensitivity/examples5"),
]
RETRIEVAL_THRESHOLD = 0.7


def retrieval_only(run):
    pred = {d: set() for d in run["pred"]}
    for t in run["traces"]:
        if t["candidates"] and t["candidates"][0][1] >= RETRIEVAL_THRESHOLD:
            pred[t["doc"]].add(parent_id(t["candidates"][0][0]))
    return {"gold": run["gold"], "pred": pred}


def main(out="paper/results/sensitivity.csv"):
    rows = []
    for ds in DATASETS:
        default = load(f"runs/{ds}/qwen38/best", with_traces=True)
        s = evaluate(default["gold"], default["pred"])
        rows.append({"dataset": NAMES[ds], "configuration": "Default", "precision": pct(s["precision"]),
                     "recall": pct(s["recall"]), "micro_f1": pct(s["micro_f1"]), "d_micro_ci": ""})
        for label, name in ROWS:
            if name is None:
                run = retrieval_only(default)
            elif os.path.isdir(f"runs/{ds}/qwen38/{name}"):
                run = load(f"runs/{ds}/qwen38/{name}")
            else:
                continue
            s = evaluate(run["gold"], run["pred"])
            lo, hi, _, _ = paired(default, run)
            rows.append({"dataset": NAMES[ds], "configuration": label, "precision": pct(s["precision"]),
                         "recall": pct(s["recall"]), "micro_f1": pct(s["micro_f1"]),
                         "d_micro_ci": f"[{pct(lo)}, {pct(hi)}]"})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"  {r['dataset']:8} {r['configuration']:34} P {r['precision']:5} R {r['recall']:5} "
              f"micro {r['micro_f1']:5} {r['d_micro_ci']}")


if __name__ == "__main__":
    main()
