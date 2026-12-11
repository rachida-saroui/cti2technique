import pytest

from cti2technique.metrics import evaluate, macro_f1, micro_prf, per_document_prf

GOLD = {"a": {"techniques": ["T1", "T2"]}, "b": {"techniques": ["T3"]}}


def test_micro_pools_pairs_over_documents():
    precision, recall, f1 = micro_prf(GOLD, {"a": ["T1", "T9"], "b": ["T3"]})
    assert (precision, recall) == (2 / 3, 2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_prediction_for_document_without_gold_is_a_false_positive():
    precision, recall, _ = micro_prf(GOLD, {"a": ["T1", "T2"], "b": ["T3"], "c": ["T4"]})
    assert precision == 3 / 4 and recall == 1.0


def test_macro_is_mean_of_document_f1():
    assert macro_f1(GOLD, {"a": ["T1", "T2"], "b": []}) == 0.5


def test_correct_abstention_scores_one():
    assert macro_f1({"a": {"techniques": []}}, {"a": []}) == 1.0


def test_evaluate_counts_documents():
    assert evaluate(GOLD, {"a": ["T1"]})["documents"] == 2


def test_per_document_scores_follow_the_sok_definition():
    precision, recall, f1 = per_document_prf(GOLD, {"a": ["T1", "T9"], "b": []})
    assert precision == pytest.approx((0.5 + 0.0) / 2)
    assert recall == pytest.approx((0.5 + 0.0) / 2)
    assert f1 == macro_f1(GOLD, {"a": ["T1", "T9"], "b": []})
