"""DSC: 77 CISA advisories (2020-2024) released with TTPFShot (github.com/ait-cti/TTPFShot).

Test only: there is no train split, so the examples must come from the other datasets
(--examples-from others or a dataset name). Gold is the technique IDs of each advisory's
ATT&CK tables, folded to their parent unless subtechniques=True; tactic and ICS IDs are
ignored, which leaves 73 of the 77 advisories. The text is TTPFShot's CleanText column, which has the tables removed.
"""
import ast
import csv
import sys

from cti2technique.kb import parent_id

PATH = "data/dsc/CISA-crawl-rt-ttp-ct.csv"
SPLITS = ("test",)
TRAIN_SPLIT = None


def _rows(split, path, subtechniques=False):
    if split not in SPLITS:
        raise ValueError(f"DSC has no {split!r} split; expected one of {SPLITS}")
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            techniques = {t.strip().upper() if subtechniques else parent_id(t) for t in ast.literal_eval(row["TTP"]) if t.upper().startswith("T1")}
            if techniques:
                yield row["URL"].rstrip("/").rsplit("/", 1)[-1], row["CleanText"], techniques


def load_docs(split, path=PATH):
    from cti2technique.reports import split_sentences  # imported here: reports imports this package
    docs = {}
    for name, text, _ in _rows(split, path):
        docs[name] = [s for line in text.splitlines() for s in split_sentences(line)]
    return dict(sorted(docs.items()))


def load_gold(split, path=PATH, subtechniques=False):
    return {name: {"techniques": sorted(tids)} for name, _, tids in sorted(_rows(split, path, subtechniques))}

