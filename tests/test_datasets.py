import csv
import json

import pytest

from cti2technique import datasets
from cti2technique.datasets import annoctr, cti_hal, dsc, tram


@pytest.fixture
def tram_file(tmp_path):
    rows = []
    for i in range(10):
        title = f"doc{i:02d}"
        rows += [
            {"doc_title": title, "sentence": "title: ignored metadata line here", "labels": ["T1001"]},
            {"doc_title": title, "sentence": f"The actor ran a script number {i} on the host.", "labels": ["T1059.001"]},
            {"doc_title": title, "sentence": "Too short.", "labels": ["T1105"]},
            {"doc_title": title, "sentence": "It then encrypted every file on the share.", "labels": []},
        ]
    path = tmp_path / "tram.json"
    path.write_text(json.dumps(rows))
    titles = tmp_path / "test_titles.json"
    titles.write_text(json.dumps(["doc08", "doc09"]))
    return str(path), str(titles)


def test_tram_split_follows_the_test_title_list(tram_file):
    train = tram.load_docs("train", *tram_file)
    test = tram.load_docs("test", *tram_file)
    assert sorted(train) == [f"doc{i:02d}" for i in range(8)]
    assert sorted(test) == ["doc08", "doc09"]
    with pytest.raises(ValueError):
        tram.load_docs("dev", *tram_file)


def test_tram_rejects_unknown_test_titles(tram_file, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(["doc08", "missing"]))
    with pytest.raises(ValueError):
        tram.load_docs("test", tram_file[0], str(bad))


def test_tram_docs_drop_metadata_and_short_lines(tram_file):
    assert tram.load_docs("test", *tram_file)["doc08"] == [
        "The actor ran a script number 8 on the host.", "It then encrypted every file on the share."]


def test_tram_gold_uses_parents_and_keeps_every_label(tram_file):
    assert tram.load_gold("test", *tram_file)["doc09"]["techniques"] == ["T1001", "T1059", "T1105"]


def test_tram_keeps_sub_techniques_when_asked(tram_file):
    assert tram.load_gold("test", *tram_file, subtechniques=True)["doc09"]["techniques"] == \
        ["T1001", "T1059.001", "T1105"]
    assert {t for _, tids in tram.labeled_examples(*tram_file, subtechniques=True) for t in tids} == {"T1059.001"}
    assert {t for _, tids in tram.labeled_examples(*tram_file) for t in tids} == {"T1059"}


def test_annoctr_links_fold_to_parents_unless_asked(tmp_path):
    links = tmp_path / "linking_mitre_only"
    links.mkdir()
    context = {"entity_type": "TECHNIQUE", "_context_left": "the actor then", "_context_right": "to hide its tracks"}
    rows = [{"document": "r1", "label_link": "https://attack.mitre.org/techniques/T1070/004", "mention": "deleted files", **context},
            {"document": "r1", "label_link": "https://attack.mitre.org/techniques/T1059", "mention": "ran scripts", **context},
            {"document": "r1", "label_link": "https://attack.mitre.org/tactics/TA0005", "mention": "evasion", **context}]
    for split in ("train", "test"):
        (links / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    assert annoctr.load_gold("test", str(tmp_path))["r1"]["techniques"] == ["T1059", "T1070"]
    assert annoctr.load_gold("test", str(tmp_path), subtechniques=True)["r1"]["techniques"] == ["T1059", "T1070.004"]
    assert {t for _, tids in annoctr.labeled_examples(str(tmp_path), subtechniques=True) for t in tids} == \
        {"T1059", "T1070.004"}


def test_tram_examples_come_from_train_documents_only(tram_file):
    texts = {text for text, _ in tram.labeled_examples(*tram_file)}
    assert len(texts) == 8
    assert not any("number 8" in t or "number 9" in t for t in texts)


def test_tram_train_sentences_keep_unlabeled_train_sentences(tram_file):
    examples = dict(tram.train_sentences(*tram_file))
    assert examples["It then encrypted every file on the share."] == []
    assert examples["The actor ran a script number 3 on the host."] == ["T1059"]
    assert not any("number 8" in t or "number 9" in t or t.startswith("title:") for t in examples)


def test_cti_hal_train_sentences_keep_unannotated_sentences(tmp_path):
    docs = {f"g__r{i}": ["The group sent Spear-Phishing emails to staff.", "Nothing happened on Monday at all."]
            for i in range(5)}
    data = {"docs": docs, "gold": {d: ["T1566"] for d in docs},
            "annotations": {d: [["spear-phishing emails", "T1566"]] for d in docs}}
    path = tmp_path / "cti_hal.json"
    path.write_text(json.dumps(data))
    assert dict(cti_hal.train_sentences(str(path))) == {
        "The group sent Spear-Phishing emails to staff.": ["T1566"], "Nothing happened on Monday at all.": []}


def test_cti_hal_examples_match_phrases_ignoring_case_and_spacing(tmp_path):
    docs = {f"g__r{i}": [f"In report {i} the group sent Spear-Phishing emails to staff."] for i in range(5)}
    data = {"docs": docs, "gold": {d: ["T1566"] for d in docs},
            "annotations": {d: [["spear-phishing   emails", "T1566"], ["not in the text", "T1059"]] for d in docs}}
    path = tmp_path / "cti_hal.json"
    path.write_text(json.dumps(data))
    examples = cti_hal.labeled_examples(str(path))
    assert len(examples) == 4                      # the 4 train reports; r4 is test
    assert all(tids == ["T1566"] for _, tids in examples)


SOURCES = {
    "annoctr": [("a1 text", ["T1"]), ("a2 text", ["T1"]), ("shared text", ["T2"])],
    "tram": [("t1 text", ["T1"]), ("t2 text", ["T3"]), ("t3 text", ["T3"])],
    "cti_hal": [("c1 text", ["T2"]), ("shared text", ["T4"])],
}


def texts(examples):
    return [t for t, _ in examples]


def test_examples_own_and_others():
    examples, stats = datasets.build_examples("annoctr", "own", sources=SOURCES)
    assert texts(examples) == ["a1 text", "a2 text", "shared text"]
    examples, stats = datasets.build_examples("annoctr", "others", sources=SOURCES)
    assert texts(examples) == ["c1 text", "shared text", "t1 text", "t2 text", "t3 text"]
    assert stats["examples_by_source"] == {"cti_hal": 2, "tram": 3}


def test_own_plus_rare_only_fills_rare_techniques():
    examples, stats = datasets.build_examples("annoctr", "own-plus-rare", rare_below=2, sources=SOURCES)
    # T1 already has 2 own examples, so t1 is not added; T2 has one, T3 none.
    assert texts(examples) == ["a1 text", "a2 text", "shared text", "c1 text", "t2 text", "t3 text"]
    assert stats["examples_by_source"] == {"annoctr": 3, "cti_hal": 1, "tram": 2}


def test_examples_drop_texts_found_in_evaluation_sentences():
    examples, stats = datasets.build_examples("annoctr", "own", exclude_sentences=["Some SHARED   text here"],
                                      sources=SOURCES)
    assert "shared text" not in texts(examples)
    assert stats["dropped_as_eval_duplicates"] == {"annoctr": 1}


def test_unknown_dataset_and_mode_are_rejected():
    with pytest.raises(ValueError):
        datasets.build_examples("nope", "own", sources=SOURCES)
    with pytest.raises(ValueError):
        datasets.build_examples("annoctr", "pooled", sources=SOURCES)


def test_examples_drop_texts_that_contain_a_long_evaluation_sentence():
    long_sentence = "The actors used RDP to move laterally to the domain controller"
    sources = {"annoctr": [(f"Report quote: {long_sentence}, then dumped credentials.", ["T1021"]),
                           ("Create or modify system process: Windows Service was used.", ["T1543"])],
               "tram": [], "cti_hal": []}
    examples, stats = datasets.build_examples("annoctr", "own", sources=sources,
                                      exclude_sentences=[long_sentence, "Create or modify system process:"])
    # The short heading is not treated as a duplicate; the long sentence is.
    assert texts(examples) == ["Create or modify system process: Windows Service was used."]
    assert stats["dropped_as_eval_duplicates"] == {"annoctr": 1}


def test_fallback_counts_only_examples_that_survive_the_duplicate_filter():
    sources = {"annoctr": [("own example one", ["T1"]), ("own duplicate of a test line", ["T1"])],
               "tram": [("foreign example", ["T1"])], "cti_hal": []}
    examples, _ = datasets.build_examples("annoctr", "own-plus-rare", rare_below=2, sources=sources,
                                  exclude_sentences=["this is own duplicate of a test line indeed"])
    assert texts(examples) == ["own example one", "foreign example"]


def test_train_sentences_drop_evaluation_duplicates(monkeypatch):
    monkeypatch.setattr(tram, "train_sentences", lambda subtechniques=False: [("seen in test sentence", ["T1"]), ("other text", [])])
    examples, stats = datasets.build_train_sentences("tram", exclude_sentences=["Seen in test sentence"])
    assert examples == [("other text", [])]
    assert stats == {"source": "own", "datasets": ["tram"], "sentences": 1, "unlabeled": 1,
                     "dropped_as_eval_duplicates": 1}
    with pytest.raises(ValueError):
        datasets.build_train_sentences("nope")


def test_annoctr_train_sentences_place_mentions_by_context(tmp_path):
    (tmp_path / "text" / "train").mkdir(parents=True)
    (tmp_path / "linking_mitre_only").mkdir()
    (tmp_path / "text" / "train" / "r1.txt").write_text(
        "The actor sent a spearphishing email to the staff.\nNothing else happened that day at all.\n")
    link = {"document": "r1", "mention": "spearphishing email", "context_left": "The actor sent a",
            "context_right": "to the staff.", "entity_type": "TECHNIQUE",
            "label_link": "https://attack.mitre.org/techniques/T1566/001"}
    (tmp_path / "linking_mitre_only" / "train.jsonl").write_text(json.dumps(link) + "\n")
    assert dict(annoctr.train_sentences(str(tmp_path))) == {
        "The actor sent a spearphishing email to the staff.": ["T1566"],
        "Nothing else happened that day at all.": []}


def test_mining_counts_sentence_level_confusions_per_document():
    from experiments.mine_hint_pairs import mine_sentences
    gold = {("d1", "the actor ran a script."): {"T1059"}, ("d2", "the actor ran a script again."): {"T1059"}}
    traces = [json.dumps({"doc": "d1", "sentence": "The actor ran a script.", "committed": ["T1204"]}),
              json.dumps({"doc": "d2", "sentence": "The actor ran a script again.", "committed": ["T1059"]}),
              json.dumps({"doc": "d3", "sentence": "Unlabeled line here.", "committed": ["T1105"]})]
    assert dict(mine_sentences(traces, gold)) == {frozenset(("T1059", "T1204")): {"d1"}}


def test_source_datasets_per_source():
    assert datasets.source_datasets("tram", "own") == ["tram"]
    assert datasets.source_datasets("tram", "annoctr") == ["annoctr"]
    assert datasets.source_datasets("tram", "others") == ["annoctr", "cti_hal"]
    assert datasets.source_datasets("tram", "all") == ["tram", "annoctr", "cti_hal"]
    assert datasets.source_datasets("tram", "own-plus-rare") == ["tram", "annoctr", "cti_hal"]


def test_examples_all_and_named_source():
    examples, stats = datasets.build_examples("tram", "all", sources=SOURCES)
    assert texts(examples) == ["t1 text", "t2 text", "t3 text", "a1 text", "a2 text", "shared text", "c1 text"]
    assert dict(examples)["shared text"] == ["T2"]            # a text keeps the labels of its first source
    examples, stats = datasets.build_examples("tram", "annoctr", sources=SOURCES)
    assert texts(examples) == ["a1 text", "a2 text", "shared text"]
    assert stats["examples_by_source"] == {"annoctr": 3}


def test_train_sentences_follow_the_source():
    sources = {"annoctr": [("a line", ["T1"]), ("a none line", [])], "tram": [("t line", [])],
               "cti_hal": [("c line", ["T2"])]}
    examples, stats = datasets.build_train_sentences("tram", "annoctr", sources=sources)
    assert examples == [("a line", ["T1"]), ("a none line", [])]
    examples, stats = datasets.build_train_sentences("tram", "all", sources=sources)
    assert [t for t, _ in examples] == ["t line", "a line", "a none line", "c line"]
    with pytest.raises(ValueError):
        datasets.build_train_sentences("tram", "own-plus-rare", sources=sources)


def test_dsc_gold_keeps_enterprise_parents_and_skips_advisories_without_them(tmp_path):
    path = tmp_path / "dsc.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "RawText", "TTP", "CleanText", "URL"])
        w.writerow([0, "", "{'T1059.001', 'T1105', 'TA0010'}",
                    "SUMMARY\nThe actors ran PowerShell scripts. Then they downloaded more tools.\nToo short.",
                    "https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-001a"])
        w.writerow([1, "", "{'T0801', 'TA0010'}", "An ICS advisory with several words.",
                    "https://www.cisa.gov/news-events/cybersecurity-advisories/aa22-103a"])
    assert dsc.load_gold("test", path) == {"aa24-001a": {"techniques": ["T1059", "T1105"]}}
    assert dsc.load_gold("test", path, subtechniques=True) == {"aa24-001a": {"techniques": ["T1059.001", "T1105"]}}
    assert dsc.load_docs("test", path) == {
        "aa24-001a": ["The actors ran PowerShell scripts.", "Then they downloaded more tools."]}


def test_test_only_dataset_takes_examples_from_the_others():
    assert datasets.source_datasets("dsc", "others") == ["annoctr", "cti_hal", "tram"]
    assert datasets.source_datasets("dsc", "tram") == ["tram"]
    for source in ("own", "all", "own-plus-rare"):
        with pytest.raises(ValueError):
            datasets.source_datasets("dsc", source)
    assert "dsc" not in datasets.source_datasets("tram", "others")
