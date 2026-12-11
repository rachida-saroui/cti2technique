"""AnnoCTR (Lange et al., LREC-COLING 2024), with its official train/dev/test split.

Gold is document level: the technique IDs linked anywhere in a report, folded to
their parent unless subtechniques=True (AnnoCTR links 7 sub-techniques in test, 16 in train).
The labeled examples are the train split's technique mentions with their context.
"""
import json
import os
import re
from pathlib import Path

from cti2technique.datasets.common import MIN_WORDS, clean_text, group_examples

ROOT = "data/anno-ctr-lrec-coling-2024/AnnoCTR"
SPLITS = ("train", "dev", "test")
TRAIN_SPLIT = "train"
TECHNIQUE_LINK = re.compile(r"/techniques/(T\d{4})(?:/(\d{3}))?")


def load_docs(split, root=ROOT):
    directory = os.path.join(root, "text", split)
    docs = {}
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name), encoding="utf-8", errors="ignore") as f:
            lines = (line.strip() for line in f.read().split("\n"))
        docs[Path(name).stem] = [line for line in lines if len(line.split()) >= MIN_WORDS]
    return docs


def _links(split, root):
    with open(os.path.join(root, "linking_mitre_only", f"{split}.jsonl")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _technique(link, subtechniques):
    match = TECHNIQUE_LINK.search(link or "")
    if not match:
        return None
    return f"{match.group(1)}.{match.group(2)}" if subtechniques and match.group(2) else match.group(1)


def load_gold(split, root=ROOT, subtechniques=False):
    gold = {}
    for ex in _links(split, root):
        tid = _technique(ex.get("label_link"), subtechniques)
        if tid:
            gold.setdefault(ex["document"], set()).add(tid)
    return {doc: {"techniques": sorted(tids)} for doc, tids in sorted(gold.items())}


def labeled_examples(root=ROOT, subtechniques=False):
    pairs = []
    for ex in _links(TRAIN_SPLIT, root):
        tid = _technique(ex.get("label_link"), subtechniques)
        if ex.get("entity_type") != "TECHNIQUE" or not tid:
            continue
        left = ex.get("_context_left", ex.get("context_left", ""))
        right = ex.get("_context_right", ex.get("context_right", ""))
        text = clean_text(f"{left} {ex.get('mention', '')} {right}")
        if len(text.split()) >= MIN_WORDS:
            pairs.append((text, tid))
    return group_examples(pairs)


def _squash(text):
    return re.sub(r"\s+", "", text).lower()


def train_sentences(root=ROOT, subtechniques=False):
    """Every train line with the techniques mentioned in it; lines without a mention get an empty list.

    A mention is placed by its surrounding text (60 characters each side), compared without
    whitespace because the contexts and the text files do not break spaces the same way.
    """
    docs = load_docs(TRAIN_SPLIT, root)
    labels = {doc: [set() for _ in lines] for doc, lines in docs.items()}
    squashed = {doc: [_squash(line) for line in lines] for doc, lines in docs.items()}
    for ex in _links(TRAIN_SPLIT, root):
        tid = _technique(ex.get("label_link"), subtechniques)
        if not tid or ex["document"] not in docs:
            continue
        key = _squash(ex.get("context_left", "")[-60:] + ex.get("mention", "") + ex.get("context_right", "")[:60])
        for i, line in enumerate(squashed[ex["document"]]):
            if key in line:
                labels[ex["document"]][i].add(tid)
    sentences = {}
    for doc, lines in docs.items():
        for line, tids in zip(lines, labels[doc]):
            sentences.setdefault(clean_text(line), set()).update(tids)
    return [(text, sorted(tids)) for text, tids in sentences.items() if text]


SOK_VOCABULARY = Path(__file__).parents[1] / "resources" / "sok_annoctr_techniques.json"


def closed_set_vocabulary():
    """The 118 technique IDs of the SoK closed-set AnnoCTR experiments (Büchel et al.,
    BOSCH_TECHNIQUES_LABELS). Two are Mobile techniques, so use --mobile to cover all of them."""
    with open(SOK_VOCABULARY) as f:
        return set(json.load(f))
