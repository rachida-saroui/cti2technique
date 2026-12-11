"""Annotations lost by skipping lines under 5 words, per dataset and split.

    python -m experiments.analysis.short_lines
"""
import json
import os
from collections import defaultdict

from cti2technique.datasets import annoctr, cti_hal, tram
from cti2technique.datasets.common import MIN_WORDS, normalize
from cti2technique.kb import parent_id


def _summary(annotations):
    """annotations: [(doc, tid, kept)] -> counts."""
    kept_pairs = {(d, t) for d, t, kept in annotations if kept}
    all_pairs = {(d, t) for d, t, _ in annotations}
    return {"annotations": len(annotations),
            "annotations_on_dropped_units": sum(not kept for *_, kept in annotations),
            "gold_pairs": len(all_pairs),
            "gold_pairs_without_kept_evidence": len(all_pairs - kept_pairs)}


def annoctr_counts(split, root=annoctr.ROOT):
    lines = {}
    directory = os.path.join(root, "text", split)
    for name in os.listdir(directory):
        with open(os.path.join(directory, name), encoding="utf-8", errors="ignore") as f:
            lines[os.path.splitext(name)[0]] = [normalize(l) for l in f.read().split("\n") if l.strip()]
    out = []
    for ex in annoctr._links(split, root):
        match = annoctr.TECHNIQUE_LINK.search(ex.get("label_link", ""))
        if not match or ex["document"] not in lines:
            continue
        mention = normalize(ex.get("mention", ""))
        left = normalize(ex.get("_context_left", ex.get("context_left", "")))[-30:]
        right = normalize(ex.get("_context_right", ex.get("context_right", "")))[:30]
        hosts = [l for l in lines[ex["document"]]
                 if mention and ((left + " " + mention).strip() in l or (mention + " " + right).strip() in l)]
        hosts = hosts or [l for l in lines[ex["document"]] if mention and mention in l]
        out.append((ex["document"], match.group(1), any(len(h.split()) >= MIN_WORDS for h in hosts)))
    return _summary(out)


def tram_counts(split):
    rows = tram._rows(tram.PATH)
    titles = tram._split_titles(split, rows)
    out = []
    for r in rows:
        if r["doc_title"] in titles:
            s = r["sentence"].strip()
            kept = not tram._is_metadata(s) and len(s.split()) >= MIN_WORDS
            out += [(r["doc_title"], parent_id(t), kept) for t in r.get("labels", [])]
    return _summary(out)


def cti_hal_counts(split):
    data = cti_hal._load(cti_hal.PATH)
    out = []
    for doc in cti_hal._split_names(split, data):
        sentences = [normalize(s) for s in data["docs"][doc]]
        for phrase, tid in data["annotations"][doc]:
            phrase = normalize(phrase)
            out.append((doc, tid, bool(phrase) and any(phrase in s for s in sentences)))
    result = _summary(out)
    result["note"] = "CTI-HAL phrases not found in a kept sentence: short sentences and PDF extraction differences"
    return result


def main():
    result = {f"annoctr_{s}": annoctr_counts(s) for s in ("train", "dev", "test")}
    result.update({f"tram_{s}": tram_counts(s) for s in ("train", "test")})
    result.update({f"cti_hal_{s}": cti_hal_counts(s) for s in ("train", "test")})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
