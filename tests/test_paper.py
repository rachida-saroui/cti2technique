from paper.common import evaluate, paired


def test_evaluate_and_paired():
    gold = {"a": {"T1"}, "b": {"T2", "T3"}, "c": set()}
    pred = {"a": {"T1"}, "b": {"T2"}, "c": set()}
    s = evaluate(gold, pred)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 1)
    assert s["micro_lo"] <= s["micro_f1"] <= s["micro_hi"]
    # an empty document with no prediction scores 1
    assert abs(s["macro_f1"] - (1 + 2 / 3 + 1) / 3) < 1e-9
    run = {"gold": gold, "pred": pred}
    assert paired(run, run) == (0.0, 0.0, 0.0, 0.0)
