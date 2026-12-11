import re

MIN_WORDS = 5   # shorter lines are headings, table cells or boilerplate


def clean_text(text):
    text = re.sub(r"\(Citation:[^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text):
    return " ".join(text.lower().split())


def split_by_name(names, train_fraction=0.8):
    """Deterministic split for datasets without an official one: sorted names, first 80% train."""
    names = sorted(names)
    n_train = int(train_fraction * len(names))
    return names[:n_train], names[n_train:]


def group_examples(pairs):
    """[(text, tid), ...] -> [(text, [tids])], keeping first-occurrence order of the texts."""
    by_text = {}
    for text, tid in pairs:
        by_text.setdefault(text, set()).add(tid)
    return [(text, sorted(tids)) for text, tids in by_text.items()]
