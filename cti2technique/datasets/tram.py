"""TRAM2 (MITRE CTID), sentence-level labels over 50 ATT&CK techniques.

Split of Büchel et al. (SoK): 31 test reports listed in resources/tram_sok_test.json,
the other 120 are train. Gold is not restricted to the 50 labels.
Parent level by default; with subtechniques=True labels are kept as annotated.
"""
import json
from pathlib import Path

from cti2technique.datasets.common import MIN_WORDS, clean_text, group_examples
from cti2technique.kb import parent_id

PATH = "data/tram2/multi_label.json"
TEST_TITLES = str(Path(__file__).parents[1] / "resources" / "tram_sok_test.json")
SPLITS = ("train", "test")
TRAIN_SPLIT = "train"


def _rows(path):
    with open(path) as f:
        return json.load(f)


def _is_metadata(sentence):
    return sentence.startswith(("title:", "url:"))


def _split_titles(split, rows, test_titles=TEST_TITLES):
    if split not in SPLITS:
        raise ValueError(f"TRAM2 has no {split!r} split; expected one of {SPLITS}")
    with open(test_titles) as f:
        test = set(json.load(f))
    titles = {r["doc_title"] for r in rows}
    if not test <= titles:
        raise ValueError(f"{len(test - titles)} test titles of {test_titles} are not in the TRAM2 file")
    return test if split == "test" else titles - test


def load_docs(split, path=PATH, test_titles=TEST_TITLES):
    rows = _rows(path)
    titles = _split_titles(split, rows, test_titles)
    docs = {}
    for r in rows:
        sentence = r["sentence"].strip()
        if r["doc_title"] in titles and not _is_metadata(sentence) and len(sentence.split()) >= MIN_WORDS:
            docs.setdefault(r["doc_title"], []).append(sentence)
    return dict(sorted(docs.items()))


def _label(tid, subtechniques):
    return tid.strip().upper() if subtechniques else parent_id(tid)


def load_gold(split, path=PATH, test_titles=TEST_TITLES, subtechniques=False):
    rows = _rows(path)
    titles = _split_titles(split, rows, test_titles)
    gold = {}
    for r in rows:
        if r["doc_title"] in titles:
            gold.setdefault(r["doc_title"], set()).update(_label(t, subtechniques) for t in r.get("labels", []))
    return {doc: {"techniques": sorted(tids)} for doc, tids in sorted(gold.items())}


def labeled_examples(path=PATH, test_titles=TEST_TITLES, subtechniques=False):
    rows = _rows(path)
    titles = _split_titles(TRAIN_SPLIT, rows, test_titles)
    pairs = []
    for r in rows:
        sentence = r["sentence"].strip()
        if (r["doc_title"] in titles and r.get("labels") and not _is_metadata(sentence)
                and len(sentence.split()) >= MIN_WORDS):
            pairs.extend((clean_text(sentence), _label(t, subtechniques)) for t in r["labels"])
    return group_examples(pairs)


def train_sentences(path=PATH, test_titles=TEST_TITLES, subtechniques=False):
    """Every train sentence with its techniques; unlabeled sentences get an empty list."""
    rows = _rows(path)
    titles = _split_titles(TRAIN_SPLIT, rows, test_titles)
    sentences = {}
    for r in rows:
        sentence = r["sentence"].strip()
        if r["doc_title"] in titles and not _is_metadata(sentence) and len(sentence.split()) >= MIN_WORDS:
            sentences.setdefault(clean_text(sentence), set()).update(_label(t, subtechniques) for t in r.get("labels", []))
    return [(text, sorted(tids)) for text, tids in sentences.items()]
