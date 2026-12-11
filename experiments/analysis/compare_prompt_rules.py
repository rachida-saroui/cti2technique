"""Default pipeline vs runs without prompt rules (Qwen3.8, test sets).

Run from the repository root:
    python -m experiments.analysis.compare_prompt_rules
"""
import os

from paper.common import DATASETS, NAMES, evaluate, load, paired, pct

RECON = {"TA0042", "TA0043"}


def sentence_stats(run):
    sel = [len(t["selected"]) for t in run["traces"]]
    recon = sum(1 for t in run["traces"] for tid in t["selected"]
                if RECON & set(run["kb"].get(tid, {}).get("tactic_ids", [])))
    total = sum(sel)
    return dict(any=pct(sum(1 for n in sel if n) / len(sel)), three=pct(sum(1 for n in sel if n >= 3) / len(sel)),
                per_sentence=round(total / len(sel), 3), recon=pct(recon / total if total else 0.0))


VARIANTS = ["drop_cardinality", "drop_active", "drop_recon", "no_prompt_rules"]


def line(label, run):
    s = evaluate(run["gold"], run["pred"])
    t = sentence_stats(run)
    print(f"  {label:16s} P {pct(s['precision']):5} R {pct(s['recall']):5} "
          f"micro {pct(s['micro_f1']):5} [{pct(s['micro_lo'])}, {pct(s['micro_hi'])}] "
          f"macro {pct(s['macro_f1']):5} | sentences with >=1 technique {t['any']}%, "
          f"with 3 {t['three']}%, per sentence {t['per_sentence']}, recon/resdev {t['recon']}% of selections")


def main():
    for ds in DATASETS:
        base = load(os.path.join("runs", ds, "qwen38", "best"), with_traces=True)
        print(f"\n{NAMES[ds]}")
        line("default", base)
        for name in VARIANTS:
            path = os.path.join("outputs", ds, "qwen38", "ablations", name)
            if not os.path.exists(os.path.join(path, "metrics_test.json")):
                print(f"  {name:16s} not finished")
                continue
            new = load(path, with_traces=True)
            line(name, new)
            lo, hi, mlo, mhi = paired(base, new)
            print(f"  {'':16s} minus default: micro [{pct(lo)}, {pct(hi)}], macro [{pct(mlo)}, {pct(mhi)}]")


if __name__ == "__main__":
    main()
