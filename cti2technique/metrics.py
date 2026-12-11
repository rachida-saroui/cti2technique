"""Document-level technique F1.

gold: {doc: {"techniques": [...]}}, predictions: {doc: [...]}. Documents present in
either one are scored, so predictions for a document without gold are false positives.
"""


def _sets(gold, predictions, doc):
    return set(gold.get(doc, {}).get("techniques", [])), set(predictions.get(doc, []))


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def micro_prf(gold, predictions):
    """Precision, recall and F1 pooled over all (document, technique) pairs."""
    tp = fp = fn = 0
    for doc in set(gold) | set(predictions):
        g, p = _sets(gold, predictions, doc)
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    return _prf(tp, fp, fn)


def macro_f1(gold, predictions):
    """Mean per-document F1 (the protocol of Büchel et al.). A document with no gold and
    no prediction is a correct abstention and scores 1."""
    scores = []
    for doc in set(gold) | set(predictions):
        g, p = _sets(gold, predictions, doc)
        if not g and not p:
            scores.append(1.0)
        else:
            scores.append(_prf(len(g & p), len(p - g), len(g - p))[2])
    return sum(scores) / len(scores) if scores else 0.0


def per_document_prf(gold, predictions):
    """Mean per-document precision, recall and F1, as computed by Büchel et al. (SoK):
    a document with no gold and no prediction scores 1; an empty side otherwise scores 0."""
    rows = []
    for doc in set(gold) | set(predictions):
        g, p = _sets(gold, predictions, doc)
        rows.append((1.0, 1.0, 1.0) if not g and not p else _prf(len(g & p), len(p - g), len(g - p)))
    return tuple(sum(r[i] for r in rows) / len(rows) if rows else 0.0 for i in range(3))


def evaluate(gold, predictions):
    precision, recall, f1 = micro_prf(gold, predictions)
    doc_precision, doc_recall, doc_f1 = per_document_prf(gold, predictions)
    return {"precision": precision, "recall": recall, "micro_f1": f1, "macro_f1": doc_f1,
            "per_document": {"precision": doc_precision, "recall": doc_recall, "f1": doc_f1},
            "documents": len(set(gold) | set(predictions))}
