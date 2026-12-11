import json
from types import SimpleNamespace

import pytest

from cti2technique.config import PipelineConfig
from cti2technique.pipeline import Pipeline, SelectionError

KB = {"techniques": {
    "T1059": {"name": "Command and Scripting Interpreter", "desc": "Adversaries may abuse interpreters."},
    "T1204": {"name": "User Execution", "desc": "An adversary may rely on a user."},
    "T1105": {"name": "Ingress Tool Transfer", "desc": "Adversaries may transfer tools."},
}}
SENTENCES = ["The actor ran a PowerShell script on the host.", "The user opened the attached invoice file."]


class FakeClient:
    """Returns queued answers and records every request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeRetriever:
    def __init__(self, examples=None):
        self.examples = examples or {}
        self.example_requests = []

    def candidates(self, sentences):
        return [[("T1059", 0.62), ("T1204", 0.55), ("T1105", 0.05)] for _ in sentences]

    def nearest_examples(self, sentences, k):
        return [[("A labeled example sentence about scripts.", ["T1059 (Command and Scripting Interpreter)"])]
                for _ in sentences]

    def examples_for(self, sentence, tids, per_tid):
        self.example_requests.append(tids)
        return {t: self.examples.get(t, []) for t in tids}


class FakeJudge:
    def __init__(self, accept):
        self.accept = accept
        self.calls = []

    def check(self, sentence, tid):
        self.calls.append((sentence, tid))
        return tid in self.accept, 0.9 if tid in self.accept else 0.1


def pipeline(client, retriever=None, judge=None, sink=None, **overrides):
    cfg = PipelineConfig(**{"confusion_lookup": False, **overrides})
    return Pipeline(cfg, KB, retriever or FakeRetriever(), judge=judge, client=client, trace_sink=sink)


def test_document_prediction_is_union_of_committed_techniques():
    client = FakeClient({"reasoning": "script", "selected_ids": ["T1059"]},
                        {"reasoning": "user", "selected_ids": ["T1204", "T1204"]})
    scores, traces, timing = pipeline(client).run_document("d", SENTENCES)
    assert scores == {"T1059": 0.62, "T1204": 0.55}
    assert [t["committed"] for t in traces] == [["T1059"], ["T1204"]]
    assert timing["sentences"] == 2 and all("seconds" in t for t in traces)


def test_candidates_below_min_score_are_neither_shown_nor_allowed():
    client = FakeClient({"reasoning": "", "selected_ids": []}, {"reasoning": "", "selected_ids": []})
    pipeline(client).run_document("d", SENTENCES)
    schema = client.requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["selected_ids"]["items"]["enum"] == ["T1059", "T1204"]
    assert "T1105" not in client.requests[0]["messages"][0]["content"]


def test_prompt_text_is_stable():
    client = FakeClient({"reasoning": "", "selected_ids": []})
    pipeline(client).select(SENTENCES[0], [("T1059", 0.62)], context=SENTENCES)
    prompt = client.requests[0]["messages"][0]["content"]
    assert prompt.startswith("Analyze this cybersecurity sentence and identify ALL MITRE ATT&CK techniques "
                             "it describes (0 to 3).\n\nTARGET SENTENCE:\nThe actor ran a PowerShell script")
    assert "  >>> The actor ran a PowerShell script on the host.\n      The user opened" in prompt
    assert "- T1059 | Command and Scripting Interpreter | score=0.620\n" in prompt
    assert prompt.endswith("selected_ids (array of 0-3 IDs).")


def test_hide_scores_keeps_candidates_and_order_without_scores():
    client = FakeClient({"reasoning": "", "selected_ids": []})
    pipeline(client, show_scores=False).select(SENTENCES[0], [("T1059", 0.62), ("T1204", 0.55)])
    prompt = client.requests[0]["messages"][0]["content"]
    assert "- T1059 | Command and Scripting Interpreter\n- T1204 | User Execution\n" in prompt
    assert "score=" not in prompt


def test_checklist_requires_an_answer_for_every_candidate():
    answer = {"reasoning": "", "checklist": {
        "T1059": {"present": True, "evidence": "ran a PowerShell script"},
        "T1204": {"present": False, "evidence": ""}}}
    client = FakeClient(answer)
    result = pipeline(client, checklist=True).select(SENTENCES[0], [("T1059", 0.6), ("T1204", 0.5)])
    checklist = client.requests[0]["response_format"]["json_schema"]["schema"]["properties"]["checklist"]
    assert checklist["required"] == ["T1059", "T1204"]
    assert result["selected"] == ["T1059"]
    assert result["evidence"] == {"T1059": {"evidence": "ran a PowerShell script"}}
    prompt = client.requests[0]["messages"][0]["content"]
    assert "check which of the candidate MITRE ATT&CK techniques it describes" in prompt
    assert "Answer for EVERY candidate" in prompt


def test_concurrent_workers_give_the_same_result_in_order():
    def answers():
        return [{"reasoning": "", "selected_ids": ["T1059"]}, {"reasoning": "", "selected_ids": ["T1204"]}]
    sequential = pipeline(FakeClient(*answers())).run_document("d", SENTENCES)
    client = FakeClient(*answers())
    parallel = pipeline(client, workers=2).run_document("d", SENTENCES)
    assert parallel[0] == sequential[0] == {"T1059": 0.62, "T1204": 0.55}
    assert [t["sentence_index"] for t in parallel[1]] == [0, 1]


def test_unparseable_answers_abort_the_run():
    client = FakeClient("{cut off", "{cut off", "{cut off")
    with pytest.raises(SelectionError):
        pipeline(client).select(SENTENCES[0], [("T1059", 0.6)])
    budgets = [r["max_tokens"] for r in client.requests]
    assert budgets == [1500, 3000, 6000]
    assert client.requests[1]["temperature"] == 0.3


def test_confusion_lookup_makes_a_second_call_with_examples():
    retriever = FakeRetriever({"T1059": [("Ran cmd.exe to list files.", ["T1059 (Command and Scripting Interpreter)"])],
                               "T1204": [("Victim opened the document.", ["T1204 (User Execution)"])]})
    client = FakeClient({"reasoning": "", "selected_ids": ["T1059", "T1204"], "confused_between": ["T1059", "T1204"]},
                        {"reasoning": "only the script", "selected_ids": ["T1059"]})
    result = pipeline(client, retriever, confusion_lookup=True).select(SENTENCES[0], [("T1059", 0.6), ("T1204", 0.5)])
    assert result["selected"] == ["T1059"]
    assert [c["purpose"] for c in result["calls"]] == ["selection", "confusion"]
    assert result["confusion"]["first_answer"] == ["T1059", "T1204"]
    first, second = (r["messages"][0]["content"] for r in client.requests)
    assert "confused_between" in first and "confused_between" not in second
    assert "YOU SAID YOU ARE TORN" in second and "Ran cmd.exe to list files." in second


def test_confusion_lookup_needs_two_techniques():
    retriever = FakeRetriever()
    client = FakeClient({"reasoning": "", "selected_ids": ["T1059"], "confused_between": ["T1059"]})
    result = pipeline(client, retriever, confusion_lookup=True).select(SENTENCES[0], [("T1059", 0.6), ("T1204", 0.5)])
    assert len(result["calls"]) == 1 and retriever.example_requests == []


def test_grounding_rejects_spans_that_are_not_quoted():
    good = {"technique_id": "T1059", "evidence": "ran a  PowerShell script", "action": "ran", "object": "script",
            "is_background_or_historical": False, "is_recommendation_or_detection": False,
            "is_negated_or_hypothetical": False, "has_attacker_action": True}
    bad = {**good, "technique_id": "T1204", "evidence": "the user clicked a link"}
    client = FakeClient({"reasoning": "", "selections": [good, bad]})
    result = pipeline(client, evidence_grounding=True).select(SENTENCES[0], [("T1059", 0.6), ("T1204", 0.5)])
    assert result["selected"] == ["T1059"]
    assert result["grounding_rejected"]["T1204"]["reasons"] == ["evidence span not verbatim in sentence/context"]


def test_nli_judge_sees_the_bare_sentence_and_can_reject():
    judge = FakeJudge(accept={"T1059"})
    client = FakeClient({"reasoning": "", "selected_ids": ["T1059", "T1204"]},
                        {"reasoning": "", "selected_ids": []})
    scores, traces, _ = pipeline(client, judge=judge).run_document("d", SENTENCES)
    assert judge.calls == [(SENTENCES[0], "T1059"), (SENTENCES[0], "T1204")]
    assert scores == {"T1059": 0.62} and traces[0]["rejected"] == ["T1204"]


def test_few_shot_examples_appear_in_the_prompt():
    client = FakeClient({"reasoning": "", "selected_ids": []}, {"reasoning": "", "selected_ids": []})
    pipeline(client, few_shot_k=1).run_document("d", SENTENCES)
    assert "SIMILAR LABELED EXAMPLES" in client.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("bad", [{}, {"reasoning": "oops"}, {"reasoning": "", "selected_ids": "T1059"}])
def test_answers_that_do_not_match_the_schema_are_retried_then_abort(bad):
    client = FakeClient(bad, bad, bad)
    with pytest.raises(SelectionError):
        pipeline(client).select(SENTENCES[0], [("T1059", 0.6)])
    assert len(client.requests) == 3


def test_every_request_is_recorded_including_retries():
    client = FakeClient({}, {"reasoning": "", "selected_ids": ["T1059"]})
    scores, traces, _ = pipeline(client).run_document("d", SENTENCES[:1])
    calls = traces[0]["calls"]
    assert traces[0]["llm_calls"] == 2
    assert [c["valid"] for c in calls] == [False, True]
    assert calls[0]["response"] == "{}" and calls[0]["error"]
    assert calls[1]["max_tokens"] == 3000 and calls[1]["temperature"] == 0.3
    assert scores == {"T1059": 0.62}


def test_traces_reach_the_sink_as_sentences_finish():
    written = []
    client = FakeClient({"reasoning": "", "selected_ids": []}, {"reasoning": "", "selected_ids": ["T1204"]})
    pipeline(client, sink=written.append).run_document("d", SENTENCES)
    assert [t["sentence_index"] for t in written] == [0, 1]


def test_a_failed_sentence_is_written_with_its_calls_before_the_run_stops():
    written = []
    client = FakeClient({}, {}, {})
    with pytest.raises(SelectionError):
        pipeline(client, sink=written.append).run_document("d", SENTENCES[:1])
    assert len(written) == 1 and written[0]["llm_calls"] == 3
    assert "error" in written[0] and all(not c["valid"] for c in written[0]["calls"])


def test_connection_errors_are_retried_and_recorded(monkeypatch):
    import httpx
    from openai import APIConnectionError
    monkeypatch.setattr("cti2technique.pipeline.time.sleep", lambda s: None)
    error = APIConnectionError(request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
    client = FakeClient(error, {"reasoning": "", "selected_ids": ["T1059"]})
    result = pipeline(client).select(SENTENCES[0], [("T1059", 0.6)])
    assert result["selected"] == ["T1059"]
    assert [c["valid"] for c in result["calls"]] == [False, True]
    assert result["calls"][0]["error"].startswith("APIConnectionError")


def test_the_endpoint_failing_too_often_stops_the_run(monkeypatch):
    import httpx
    from openai import APIConnectionError
    monkeypatch.setattr("cti2technique.pipeline.time.sleep", lambda s: None)
    error = APIConnectionError(request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
    client = FakeClient(error, error, error, error)
    with pytest.raises(SelectionError):
        pipeline(client).select(SENTENCES[0], [("T1059", 0.6)])
    assert len(client.requests) == 4


def _overflow():
    import httpx
    from openai import BadRequestError
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return BadRequestError("This model's maximum context length is 16384 tokens.",
                           response=httpx.Response(400, request=request), body=None)


def test_a_prompt_that_is_too_long_is_retried_without_context():
    long_sentence = "The actor ran a PowerShell script. " * 200
    client = FakeClient(_overflow(), {"reasoning": "", "selected_ids": ["T1059"]})
    scores, traces, _ = pipeline(client).run_document("d", [long_sentence])
    second = client.requests[1]["messages"][0]["content"]
    assert len(second) < len(long_sentence)
    assert traces[0]["shortened"] and traces[0]["llm_calls"] == 2
    assert scores == {"T1059": 0.62}


def test_few_shot_sentences_show_unlabeled_sentences_as_none():
    import numpy as np
    from cti2technique.retrieval import Retriever
    r = Retriever.__new__(Retriever)
    r.kb = KB
    r.examples, r.example_vectors = [], None
    r.shots = [("Nothing happened here at all.", []), ("Ran cmd.exe to list files.", ["T1059"]),
               ("Used an ICS technique here.", ["T0814"])]
    r.shot_vectors = np.eye(3, dtype=np.float32)
    r.embed = lambda texts: np.array([[1.0, 0.5, 0.2]], dtype=np.float32)
    [shots] = r.nearest_examples(["Target sentence."], 3)
    assert shots[0] == ("Nothing happened here at all.", [])
    assert shots[1][1] == [f"T1059 ({KB['techniques']['T1059']['name']})"]
    assert shots[2][1] == ["T0814"]
    prompt = pipeline(client=None)._prompt("Target sentence.", [("T1059", 0.5)], None, shots, "", False, "")
    assert '"Nothing happened here at all." → none' in prompt


def test_examples_are_cut_unless_full_examples():
    long_text = "The actor ran a long command " + "x" * 300
    shots = [(long_text, ["T1059 (Command and Scripting Interpreter)"])]
    default = pipeline(client=None)._prompt("Target sentence.", [("T1059", 0.5)], None, shots, "", False, "")
    assert long_text[:150] + '"' in default and long_text not in default
    full = pipeline(client=None, few_shot_chars=None)._prompt(
        "Target sentence.", [("T1059", 0.5)], None, shots, "", False, "")
    assert long_text in full


def test_a_prompt_that_never_fits_stops_the_run():
    client = FakeClient(_overflow(), _overflow())
    with pytest.raises(SelectionError):
        pipeline(client).select(SENTENCES[0], [("T1059", 0.6)], context=SENTENCES)
