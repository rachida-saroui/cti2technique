"""Numbers of the paper's result tables, recomputed from the finished runs in runs/.

    python -m paper.tables [--runs runs] [--out paper/results]

Writes one CSV per table and prints them. Scores are percentages; brackets are 95%
document-bootstrap intervals, and differences use paired resamples of the same documents.
"""
import argparse
import ast
import csv
import os
import re
import sys

from cti2technique.datasets import annoctr, tram
from cti2technique.kb import parent_id
from paper.common import DATASETS, MODELS, NAMES, evaluate, load, paired, pct, restrict, run_dir, traces

TTPFSHOT = "data/dsc/ttpfshot_predictions.csv"
TTPFSHOT_SYSTEMS = [("ttpfshot_sl", "TTPFShot, GPT-4o, few-shot"),
                    ("ttpfshot_ml", "TTPFShot, GPT-4o, multi-label few-shot"),
                    ("ttpfshot_zs", "TTPFShot, GPT-4o, zero-shot"),
                    ("ttpfshot_sl_os_mixtral", "TTPFShot, Mixtral, few-shot"),
                    ("ttpfshot_sl_os_llama-3-70b", "TTPFShot, Llama-3-70B, few-shot"),
                    ("ttpxhunter", "TTPXHunter")]


def row(label, s, **extra):
    return {"system": label, "P": pct(s["precision"]), "R": pct(s["recall"]),
            "micro_f1": pct(s["micro_f1"]), "micro_ci": f"[{pct(s['micro_lo'])}, {pct(s['micro_hi'])}]",
            "macro_f1": pct(s["macro_f1"]), "macro_ci": f"[{pct(s['macro_lo'])}, {pct(s['macro_hi'])}]",
            "tp": s["tp"], "fp": s["fp"], "fn": s["fn"], **extra}


def diff(a, b):
    """b - a in micro and macro F1, with paired intervals."""
    sa, sb = evaluate(a["gold"], a["pred"]), evaluate(b["gold"], b["pred"])
    lo, hi, Lo, Hi = paired(a, b)
    return {"d_micro": pct(sb["micro_f1"] - sa["micro_f1"]), "d_micro_ci": f"[{pct(lo)}, {pct(hi)}]",
            "d_macro": pct(sb["macro_f1"] - sa["macro_f1"]), "d_macro_ci": f"[{pct(Lo)}, {pct(Hi)}]"}


def write(out, name, rows):
    os.makedirs(out, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n== {name}")
    for r in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))


def second_call_share(path):
    ts = traces(f"{path}/traces_test.jsonl")
    return pct(sum(any(c["purpose"] == "confusion" for c in t.get("calls") or []) for t in ts) / len(ts))


def ttpfshot(gold, subtechniques=False):
    """{system: {advisory: IDs}} from TTPFShot's released predictions, for the advisories in gold."""
    def parse(cell):
        cell = re.sub(r"[^\w,.'{} ]", "", cell or "")  # same cleaning as their notebook
        try:
            ids = set(ast.literal_eval(cell)) - {"T0000"}
        except (ValueError, SyntaxError):
            return set()
        return ids if subtechniques else {parent_id(t) for t in ids}

    csv.field_size_limit(sys.maxsize)
    with open(TTPFSHOT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {col: {} for col, _ in TTPFSHOT_SYSTEMS}
    for r in rows:
        names = [d for d in gold if d in r["Unnamed: 0"].lower()]  # the column holds the advisory URL
        if names:
            doc = max(names, key=len)  # aa22-249a-0 also contains aa22-249a
            for col, _ in TTPFSHOT_SYSTEMS:
                out[col][doc] = parse(r[col])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="paper/results")
    args = ap.parse_args()
    get = lambda ds, m, name: load(run_dir(ds, m, name, args.runs))

    # Open-set results (Table 2) and how often the confusion lookup makes a second call
    main_runs, rows = {}, []
    for ds in DATASETS:
        for m in MODELS:
            run = main_runs[ds, m] = get(ds, m, "best")
            rows.append(row(f"{NAMES[ds]} {NAMES[m]}", evaluate(run["gold"], run["pred"]),
                            second_call_pct=second_call_share(run["path"])))
    write(args.out, "main", rows)

    # Model comparisons, paired (Qwen3.8 minus the others; Foundation-Sec minus its Llama base)
    rows = []
    for ds in DATASETS:
        for m in ("gemma4", "foundationsec"):
            rows.append({"system": f"{NAMES[ds]} Qwen3.8 - {NAMES[m]}", **diff(main_runs[ds, m], main_runs[ds, "qwen38"])})
    for ds in ("annoctr", "tram"):
        if os.path.isdir(run_dir(ds, "llama8b", "best", args.runs)):
            llama = get(ds, "llama8b", "best")
            rows.append({"system": f"{NAMES[ds]} Foundation-Sec - Llama-3.1-8B",
                         "llama_micro": pct(evaluate(llama["gold"], llama["pred"])["micro_f1"]),
                         **diff(llama, main_runs[ds, "foundationsec"])})
    write(args.out, "models", rows)

    # Scored on the benchmark's label set: SoK's 118 AnnoCTR IDs, TRAM2's 50 labels
    labels = {"annoctr": annoctr.closed_set_vocabulary(),
              "tram": {t for split in ("train", "test") for g in tram.load_gold(split).values() for t in g["techniques"]}}
    rows = []
    for ds, ids in labels.items():
        for m in MODELS:
            run = main_runs[ds, m]
            rows.append(row(f"{NAMES[ds]} {NAMES[m]} ({len(ids)} labels)",
                            evaluate(restrict(run["gold"], ids), restrict(run["pred"], ids))))
        fp = [t for d, p in main_runs[ds, "qwen38"]["pred"].items() for t in p - main_runs[ds, "qwen38"]["gold"].get(d, set())]
        rows.append({"system": f"{NAMES[ds]} Qwen3.8: false positives outside the label set",
                     "share": pct(sum(t not in ids for t in fp) / len(fp)), "fp": len(fp)})
    # SoK's TRAM2 labels are the exact annotated IDs, 24 of them sub-techniques: score the sub-technique run on them
    ids = {t for split in ("train", "test") for g in tram.load_gold(split, subtechniques=True).values()
           for t in g["techniques"]}
    run = get("tram", "qwen38", "best_sub")
    rows.append(row(f"TRAM2 Qwen3.8 sub-technique run ({len(ids)} exact labels)",
                    evaluate(restrict(run["gold"], ids), restrict(run["pred"], ids))))
    write(args.out, "label_restricted", rows)

    # Ablations (Qwen3.8), paired with the reference run made alongside them
    rows = []
    for ds in DATASETS:
        ref_name = "best" if ds == "annoctr" else "ablations/default"
        ref = get(ds, "qwen38", ref_name)
        rows.append(row(f"{NAMES[ds]} reference ({ref_name})", evaluate(ref["gold"], ref["pred"])))
        for name in ("no_confusion", "fewshot_unlabeled", "nli", "grounding"):
            run = get(ds, "qwen38", f"ablations/{name}")
            rows.append(row(f"{NAMES[ds]} {name}", evaluate(run["gold"], run["pred"]), **diff(ref, run)))
    write(args.out, "ablations", rows)

    # Where the labeled examples come from (Qwen3.8)
    rows = []
    for ds in DATASETS:
        for name in ("best", "examples_others", "examples_own_plus_rare"):
            run = get(ds, "qwen38", name)
            rows.append(row(f"{NAMES[ds]} {name}", evaluate(run["gold"], run["pred"])))
    write(args.out, "transfer", rows)

    # DSC against TTPFShot's released predictions, parent level
    dsc = {m: get("dsc", m, "examples_others") for m in ("qwen38", "gemma4")}
    gold = dsc["qwen38"]["gold"]
    systems = ttpfshot(gold)
    base = {"gold": gold, "pred": systems["ttpfshot_sl"]}
    rows = [row(label, evaluate(gold, systems[col])) for col, label in TTPFSHOT_SYSTEMS]
    for m, run in dsc.items():
        t = run["metrics"]["timing"]
        rows.append(row(f"{NAMES[m]} (ours)", evaluate(gold, run["pred"]), **diff(base, run),
                        hours=round(t["total_seconds"] / 3600, 1), gpu=t["gpu"]))
    rerun = run_dir("dsc", "qwen38", "examples_others_rerun", args.runs)
    if os.path.isdir(rerun):
        r = load(rerun)
        rows.append(row("Qwen3.8 (ours, second run)", evaluate(gold, r["pred"]),
                        hours=round(r["metrics"]["timing"]["total_seconds"] / 3600, 1)))
    write(args.out, "dsc", rows)

    # Sub-techniques: DSC and TRAM2, at sub-technique level and folded to parents
    rows = []
    sub = {m: get("dsc", m, "examples_others_sub") for m in ("qwen38", "gemma4")}
    gold = sub["qwen38"]["gold"]
    sl = {"gold": gold, "pred": ttpfshot(gold, subtechniques=True)["ttpfshot_sl"]}
    rows.append(row("DSC TTPFShot, GPT-4o, few-shot", evaluate(gold, sl["pred"])))
    fold = lambda sets: {d: {parent_id(t) for t in v} for d, v in sets.items()}
    for m, run in sub.items():
        subs = {(d, t) for d, g in run["gold"].items() for t in g if "." in t}
        found = sum(t in run["pred"].get(d, set()) for d, t in subs)
        rows.append(row(f"DSC {NAMES[m]} sub-technique level", evaluate(run["gold"], run["pred"]), **diff(sl, run),
                        sub_gold_found=f"{found}/{len(subs)}"))
        folded = {"gold": fold(run["gold"]), "pred": fold(run["pred"])}
        rows.append(row(f"DSC {NAMES[m]} folded to parents", evaluate(folded["gold"], folded["pred"]),
                        **diff(dsc[m], folded)))
    run = get("tram", "qwen38", "best_sub")
    ids = {t for g in tram.load_gold("train", subtechniques=True).values() for t in g["techniques"]}
    fp = [t for d, p in run["pred"].items() for t in p - run["gold"].get(d, set())]
    subs = {(d, t) for d, g in run["gold"].items() for t in g if "." in t}
    folded = {"gold": fold(run["gold"]), "pred": fold(run["pred"])}
    rows.append(row("TRAM2 Qwen3.8 sub-technique level", evaluate(run["gold"], run["pred"]),
                    sub_gold_found=f"{sum(t in run['pred'].get(d, set()) for d, t in subs)}/{len(subs)}",
                    fp_outside_labels=pct(sum(t not in ids for t in fp) / len(fp))))
    rows.append(row("TRAM2 Qwen3.8 folded to parents", evaluate(folded["gold"], folded["pred"]),
                    **diff(main_runs["tram", "qwen38"], folded)))
    write(args.out, "subtechniques", rows)


if __name__ == "__main__":
    main()
