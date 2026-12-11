from experiments.analysis.sentence_level import evaluate_run


def test_sentence_level_counts_unprocessed_gold_and_misplaced_techniques():
    gold = {("d", "the actor ran powershell on the host."): {"T1059"},
            ("d", "then it stole saved browser passwords."): {"T1555"},
            ("d", "title: short"): {"T1566"}}                      # never processed: a miss
    traces = [
        {"doc": "d", "sentence": "The actor ran PowerShell on the host.", "committed": ["T1059"],
         "candidates": [["T1059", 0.7], ["T1555", 0.4]]},
        {"doc": "d", "sentence": "It then deleted its own files quietly.", "committed": ["T1555"],
         "candidates": [["T1555", 0.5]]},
    ]
    r = evaluate_run(traces, gold)
    assert r["gold_triples"] == 3 and r["gold_triples_on_unprocessed_sentences"] == 2
    assert r["sentence_level"]["precision"] == 0.5 and abs(r["sentence_level"]["recall"] - 1 / 3) < 1e-9
    assert r["false_positives_right_technique_wrong_sentence"] == 1
    assert abs(r["retrieval_ceiling"] - 1 / 3) < 1e-9
