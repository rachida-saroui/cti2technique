"""CTI-HAL (dessertlab), phrase annotations over reports of seven threat groups.

Build data/cti_hal.json first with `python -m experiments.prepare_cti_hal`.
No official split: documents sorted by name, first 80% train (52), rest test (14).
A labeled example is the train sentence that contains an annotated phrase.
CTI-HAL annotates parent techniques only.
"""
import json

from cti2technique.datasets.common import clean_text, group_examples, normalize, split_by_name

PATH = "data/cti_hal.json"
SPLITS = ("train", "test")
TRAIN_SPLIT = "train"


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"{path} not found; run `python -m experiments.prepare_cti_hal` first") from None


def _split_names(split, data):
    if split not in SPLITS:
        raise ValueError(f"CTI-HAL has no {split!r} split; expected one of {SPLITS}")
    train, test = split_by_name(data["docs"])
    return train if split == "train" else test


def load_docs(split, path=PATH):
    data = _load(path)
    return {doc: data["docs"][doc] for doc in _split_names(split, data)}


def load_gold(split, path=PATH, subtechniques=False):
    data = _load(path)
    return {doc: {"techniques": data["gold"][doc]} for doc in _split_names(split, data)}


def labeled_examples(path=PATH, subtechniques=False):
    data = _load(path)
    pairs = []
    for doc in _split_names(TRAIN_SPLIT, data):
        sentences = [(normalize(s), s) for s in data["docs"][doc]]
        for phrase, tid in data["annotations"][doc]:
            phrase = normalize(phrase)
            if not phrase:
                continue
            match = next((s for norm, s in sentences if phrase in norm), None)
            if match is not None:
                pairs.append((clean_text(match), tid))
    return group_examples(pairs)


def train_sentences(path=PATH, subtechniques=False):
    """Every train sentence with the techniques whose annotated phrase it contains (possibly none)."""
    data = _load(path)
    found = {}
    for doc in _split_names(TRAIN_SPLIT, data):
        sentences = [(normalize(s), s) for s in data["docs"][doc]]
        for _, s in sentences:
            found.setdefault(clean_text(s), set())
        for phrase, tid in data["annotations"][doc]:
            phrase = normalize(phrase)
            if not phrase:
                continue
            match = next((s for norm, s in sentences if phrase in norm), None)
            if match is not None:
                found[clean_text(match)].add(tid)
    return [(text, sorted(tids)) for text, tids in found.items() if text]
