"""Fixed disambiguation hints for technique pairs that are often confused.

A hint is added to the prompt when both techniques of its pair are among the
sentence's candidates. Hints are written for the pairs confused on a dataset's own
train split and stored as cti2technique/resources/hints/<dataset>.json; only AnnoCTR has them.
"""
import json
from pathlib import Path

HINTS_DIR = Path(__file__).parent / "resources" / "hints"


def hint_files(datasets):
    """The hint files of these datasets; raises if one has not been mined yet."""
    paths = [HINTS_DIR / f"{name}.json" for name in datasets]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"no hints yet for {', '.join(missing)} in {HINTS_DIR}")
    return [str(p) for p in paths]


class PairHints:
    def __init__(self, paths):
        self.hints = {}
        for path in [paths] if isinstance(paths, str) else paths:
            with open(path) as f:
                for e in json.load(f):
                    self.hints.setdefault(frozenset(e["pair"]), e["hint"])

    def block(self, candidate_ids):
        found = []
        for i, a in enumerate(candidate_ids):
            for b in candidate_ids[i + 1:]:
                hint = self.hints.get(frozenset((a, b)))
                if hint:
                    found.append(hint)
        if not found:
            return ""
        lines = "\n".join(f"  • {h}" for h in found)
        return f"\nCONTRASTIVE MEMORY (disambiguation hints):\n{lines}\n"
