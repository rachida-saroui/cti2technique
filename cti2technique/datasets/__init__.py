"""Dataset registry and labeled examples.

Example sources (--examples-from):
  own            the dataset's own train split (default)
  annoctr, tram, cti_hal
                 that dataset's train split
  others         the other datasets' train splits
  all            all train splits
  own-plus-rare  own, plus other datasets' examples for techniques with few own examples

Test-only datasets (DSC) have no train split: they take their examples from the others
(others or a dataset name).
"""
import re
from collections import Counter

from cti2technique.datasets import annoctr, cti_hal, dsc, tram
from cti2technique.datasets.common import normalize

DATASETS = {"annoctr": annoctr, "tram": tram, "cti_hal": cti_hal}
TEST_ONLY = {"dsc": dsc}
ALL_DATASETS = {**DATASETS, **TEST_ONLY}
EXAMPLE_SOURCES = ("own", "others", "all", "own-plus-rare", *DATASETS)


def get(name):
    try:
        return ALL_DATASETS[name]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {sorted(ALL_DATASETS)}") from None


def source_datasets(target, source):
    """Datasets whose train splits an example source draws from, the target's first."""
    if source not in EXAMPLE_SOURCES:
        raise ValueError(f"Unknown example source {source!r}; expected one of {EXAMPLE_SOURCES}")
    get(target)
    if target in TEST_ONLY and source not in ("others", *DATASETS):
        raise ValueError(f"{target} has no train split; use --examples-from others or a dataset name")
    others = [name for name in sorted(DATASETS) if name != target]
    if source == "own":
        return [target]
    if source in DATASETS:
        return [source]
    if source == "others":
        return others
    return [target] + others


def _merge(example_lists):
    """Concatenate example lists; a text already present keeps its first labels."""
    merged = {}
    for examples in example_lists:
        for text, tids in examples:
            merged.setdefault(text, tids)
    return list(merged.items())


DUPLICATE_MIN_WORDS = 8


def _duplicate_check(exclude_sentences):
    exclude = [normalize(s) for s in exclude_sentences]
    haystack = "\n".join(exclude)
    long_ones = [s for s in exclude if len(re.findall(r"\w+", s)) >= DUPLICATE_MIN_WORDS]

    def duplicate(text):
        text = normalize(text)
        return text in haystack or any(s in text for s in long_ones)
    return duplicate


def build_examples(target, source, rare_below=5, exclude_sentences=(), sources=None, subtechniques=False):
    """Return (examples, stats).

    An example is dropped if its text occurs in the evaluation text, or if it contains an
    evaluation sentence of at least DUPLICATE_MIN_WORDS words.
    sources: {name: examples} to use instead of loading the datasets (for tests).
    """
    used = source_datasets(target, source)
    if sources is None:
        sources = {name: DATASETS[name].labeled_examples(subtechniques=subtechniques) for name in used}
    duplicate = _duplicate_check(exclude_sentences)
    dropped = Counter()
    clean = {}
    for name, examples in sources.items():
        clean[name] = [(text, tids) for text, tids in examples if not duplicate(text)]
        dropped[name] = len(examples) - len(clean[name])
    sources = clean
    own = sources.get(target, [])
    others = [name for name in used if name != target]

    if source != "own-plus-rare":
        kept = _merge([sources[name] for name in used])
    else:
        kept = _merge([own])
        seen = {text for text, _ in kept}
        counts = Counter(tid for _, tids in kept for tid in tids)
        for name in others:
            for text, tids in sources[name]:
                if text in seen or not any(counts[t] < rare_below for t in tids):
                    continue
                kept.append((text, tids))
                seen.add(text)
                counts.update(tids)

    origin = {}
    for name in used:
        for text, _ in sources.get(name, []):
            origin.setdefault(text, name)
    stats = {
        "source": source,
        "rare_below": rare_below if source == "own-plus-rare" else None,
        "examples": len(kept),
        "dropped_as_eval_duplicates": {name: dropped[name] for name in used},
        "examples_by_source": dict(Counter(origin[text] for text, _ in kept)),
        "techniques": len({t for _, tids in kept for t in tids}),
    }
    return kept, stats


def build_train_sentences(target, source="own", exclude_sentences=(), sources=None, subtechniques=False):
    """Train sentences, labeled or not, for few-shot examples. Returns (sentences, stats)."""
    if source == "own-plus-rare":
        raise ValueError("few-shot sentences cannot come from own-plus-rare")
    used = source_datasets(target, source)
    if sources is None:
        sources = {name: DATASETS[name].train_sentences(subtechniques=subtechniques) for name in used}
    duplicate = _duplicate_check(exclude_sentences)
    merged = {}
    for name in used:
        for text, tids in sources[name]:
            if not duplicate(text):
                merged.setdefault(text, tids)
    kept = list(merged.items())
    total = sum(len(sources[name]) for name in used)
    stats = {"source": source, "datasets": used, "sentences": len(kept),
             "unlabeled": sum(not tids for _, tids in kept),
             "dropped_as_eval_duplicates": total - len(kept)}
    return kept, stats
