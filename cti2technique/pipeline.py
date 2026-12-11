"""Sentence-level technique selection.

For each sentence: retrieve candidates, let the LLM pick 0-3 of them (JSON schema
restricted to the candidate IDs), and if it says it is torn between candidates, ask
again with labeled examples of those. A document's prediction is the union over its sentences.
"""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from jsonschema import Draft202012Validator
from openai import (APIConnectionError, APITimeoutError, BadRequestError, InternalServerError, OpenAI,
                    RateLimitError)

MAX_PER_SENTENCE = 3

RECON_RULE = ("- Do NOT select Reconnaissance or Resource Development techniques "
              "(Gather Victim Info, Develop Capabilities, Obtain Capabilities, "
              "Search Threat Vendor Data) unless the sentence explicitly describes "
              "that specific action in this campaign.\n")

GROUNDING_RULES = (
    "- For every technique you select, quote an exact, verbatim span from the "
    "TARGET SENTENCE (or surrounding context) as \"evidence\" -- copy the text "
    "exactly, do not paraphrase or summarize. Also give the \"action\" (the "
    "attacker's verb/behavior) and the \"object\" (what it acted on) from that span.\n"
    "- Set is_background_or_historical=true if the evidence only describes the "
    "actor's general reputation, past campaigns, or capability rather than something "
    "reported as happening in this document.\n"
    "- Set is_recommendation_or_detection=true if the evidence is a defender "
    "recommendation, mitigation, or detection rule rather than observed adversary behavior.\n"
    "- Set is_negated_or_hypothetical=true if the evidence is negated (\"did not\"), "
    "conditional, or speculative (\"could\", \"may attempt to\", \"if an attacker were to\").\n"
    "- Set has_attacker_action=true only if the evidence names a concrete action the "
    "adversary performed.\n"
    "- A selection is automatically discarded if its evidence span is not an exact "
    "quote, or if is_background_or_historical, is_recommendation_or_detection, or "
    "is_negated_or_hypothetical is true, or has_attacker_action is false -- so only "
    "select a technique you would NOT flag this way.\n"
)

CONFUSION_REQUEST = (
    "\nAlso return confused_between: the IDs of two or more candidate techniques you "
    "cannot confidently tell apart for this sentence, or an empty array if you are not "
    "torn. Do not list a technique just because it appears in the candidates."
)

GROUNDING_FLAGS = ("is_background_or_historical", "is_recommendation_or_detection",
                   "is_negated_or_hypothetical", "has_attacker_action")


def _squash(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


TRANSPORT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


SHORT_SENTENCE_CHARS = 4000   # target sentence length when a prompt has to be shortened


class ContextOverflow(Exception):
    """The prompt plus the answer budget does not fit the model's context length."""


class SelectionError(RuntimeError):
    """The LLM could not produce a usable answer; the run must not continue."""


class Pipeline:
    def __init__(self, cfg, kb, retriever, judge=None, hints=None, client=None, trace_sink=None):
        """trace_sink(trace) is called when a sentence is done or has failed."""
        self.cfg = cfg
        self.kb = kb
        self.retriever = retriever
        self.judge = judge
        self.hints = hints
        # retries are handled in _complete so every request ends up in the trace
        self.client = client or OpenAI(base_url=cfg.llm_base_url, api_key="EMPTY", max_retries=0)
        self.trace_sink = trace_sink
        # embedding cache and NLI model are not thread-safe
        self._lock = threading.Lock()
        self._sink_lock = threading.Lock()

    # ---- prompt ----------------------------------------------------------------

    def _schema(self, valid_ids, ask_confusion):
        if self.cfg.checklist:
            entry = {"type": "object",
                     "properties": {"present": {"type": "boolean"}, "evidence": {"type": "string"}},
                     "required": ["present", "evidence"]}
            answer = ("checklist", {"type": "object", "properties": {tid: entry for tid in valid_ids},
                                    "required": list(valid_ids)})
        elif self.cfg.evidence_grounding:
            item = {"type": "object",
                    "properties": {"technique_id": {"type": "string", "enum": valid_ids},
                                   "evidence": {"type": "string"},
                                   "action": {"type": "string"},
                                   "object": {"type": "string"},
                                   **{flag: {"type": "boolean"} for flag in GROUNDING_FLAGS}},
                    "required": ["technique_id", "evidence", "action", "object", *GROUNDING_FLAGS]}
            answer = ("selections", {"type": "array", "items": item,
                                     "minItems": 0, "maxItems": MAX_PER_SENTENCE})
        else:
            answer = ("selected_ids", {"type": "array", "items": {"type": "string", "enum": valid_ids},
                                       "minItems": 0, "maxItems": MAX_PER_SENTENCE})
        schema = {"type": "object",
                  "properties": {"reasoning": {"type": "string"}, answer[0]: answer[1]},
                  "required": ["reasoning", answer[0]]}
        if ask_confusion:
            schema["properties"]["confused_between"] = {
                "type": "array", "items": {"type": "string", "enum": valid_ids},
                "minItems": 0, "maxItems": self.cfg.confusion_max_techniques}
            schema["required"].append("confused_between")
        return schema

    def _prompt(self, sentence, candidates, context, examples, hint_block, ask_confusion, confusion_block):
        context_block = ""
        if context and len(context) > 1:
            lines = [f"  {'>>>' if s == sentence else '   '} {s}" for s in context]
            context_block = "\nSURROUNDING CONTEXT (>>> marks the target sentence):\n" + "\n".join(lines) + "\n"
        example_block = ""
        if examples:
            lines = [f"  {i}. \"{text[:self.cfg.few_shot_chars]}\" → {', '.join(names) if names else 'none'}"
                     for i, (text, names) in enumerate(examples, 1)]
            example_block = ("\nSIMILAR LABELED EXAMPLES (from training data — use as guidance):\n"
                             + "\n".join(lines) + "\n")
        candidate_lines = "\n".join(
            f"- {tid} | {self.kb['techniques'][tid]['name']}" + (f" | score={score:.3f}" if self.cfg.show_scores else "")
            for tid, score in candidates)

        if self.cfg.checklist:
            task = "check which of the candidate MITRE ATT&CK techniques it describes"
            first_rule = "- Mark a technique present only if the sentence explicitly describes the adversary performing it.\n"
            verb = "mark a technique present"
        else:
            task = "identify ALL MITRE ATT&CK techniques it describes (0 to 3)"
            first_rule = "- Select ALL techniques that the sentence explicitly describes the adversary performing.\n"
            verb = "select a technique"
        prompt = (
            f"Analyze this cybersecurity sentence and {task}.\n\n"
            f"TARGET SENTENCE:\n{sentence}\n"
            f"{context_block}{example_block}{hint_block}\n"
            f"CANDIDATE TECHNIQUES (by semantic similarity):\n{candidate_lines}\n\n"
            "IMPORTANT RULES:\n"
            f"{first_rule}"
        )
        if self.cfg.prompt_rules:
            if "cardinality" not in self.cfg.drop_rules:
                prompt += "- Most sentences describe 0 or 1 technique; a few describe 2-3.\n"
            if "active" not in self.cfg.drop_rules:
                prompt += (f"- Only {verb} if the adversary is ACTIVELY PERFORMING it in this attack — "
                           "not background context, report metadata, or general capability descriptions.\n")
            if "recon" not in self.cfg.drop_rules:
                prompt += RECON_RULE
        if self.cfg.checklist:
            prompt += (
                "- Answer for EVERY candidate: present=true with evidence set to the words of the target "
                "sentence that show it, or present=false with evidence set to \"\".\n\n"
                "Write 1-2 sentences of overall reasoning, then fill in the checklist. Respond with JSON "
                "containing: reasoning (string) and checklist (an object with one entry per candidate ID)."
            )
        elif self.cfg.evidence_grounding:
            prompt += (
                f"{GROUNDING_RULES}"
                "- Use an empty array [] for selections if no technique applies.\n\n"
                "Write 1-2 sentences of overall reasoning, then list your selections, each with "
                "technique_id, evidence, action, object, and the four boolean flags. Respond with "
                "JSON containing: reasoning (string) and selections (array of 0-3 objects)."
            )
        else:
            prompt += (
                "- Use an empty array [] if no technique applies.\n\n"
                "Write 1-2 sentences of reasoning, then list the technique IDs. "
                "Respond with JSON containing: reasoning (string) and selected_ids (array of 0-3 IDs)."
            )
        if ask_confusion:
            prompt += CONFUSION_REQUEST
        return prompt + confusion_block

    def _confusion_block(self, confused, examples):
        lines = []
        for tid in confused:
            lines.append(f"{tid} ({self.kb['techniques'][tid]['name']}):")
            if not examples.get(tid):
                lines.append("  (no labeled training sentences for this technique)")
            for i, (text, names) in enumerate(examples.get(tid, []), 1):
                lines.append(f"  {i}. \"{text[:self.cfg.confusion_chars]}\" -> {', '.join(names) if names else 'none'}")
        return ("\n\nYOU SAID YOU ARE TORN BETWEEN THESE TECHNIQUES. Labeled sentences from annotated "
                "training data show how annotators used each one:\n"
                + "\n".join(lines)
                + "\n\nIn your reasoning, first say in 2-3 sentences how these techniques differ, judging "
                "by the labeled sentences, then decide which techniques the TARGET sentence describes. "
                "Keep the same JSON format.")

    # ---- LLM call ----------------------------------------------------------------

    def _complete(self, prompt, schema, purpose, calls):
        """Return the first answer that validates against the schema; every request is logged in calls."""
        validator = Draft202012Validator(schema)
        max_tokens, temperature = self.cfg.max_tokens, self.cfg.temperature
        attempts = transport_failures = 0
        while attempts < self.cfg.max_attempts:
            try:
                response = self.client.chat.completions.create(
                    model=self.cfg.llm_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": "ttp_selection", "schema": schema, "strict": False}},
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except BadRequestError as e:
                if "context length" not in str(e):
                    raise
                calls.append({"purpose": purpose, "prompt": prompt, "response": None, "valid": False,
                              "error": f"context overflow: {e}", "max_tokens": max_tokens,
                              "temperature": temperature})
                raise ContextOverflow(str(e)) from e
            except TRANSPORT_ERRORS as e:
                calls.append({"purpose": purpose, "prompt": prompt, "response": None, "valid": False,
                              "error": f"{type(e).__name__}: {e}", "max_tokens": max_tokens,
                              "temperature": temperature})
                transport_failures += 1
                if transport_failures > self.cfg.request_retries:
                    raise SelectionError(f"Endpoint failed {transport_failures} times: {e}") from e
                time.sleep(2 ** transport_failures)
                continue
            attempts += 1
            content = response.choices[0].message.content or ""
            try:
                answer = json.loads(content)
                error = next(iter(validator.iter_errors(answer)), None)
                error = error.message if error else None
            except json.JSONDecodeError as e:
                answer, error = None, f"invalid JSON: {e}"
            calls.append({"purpose": purpose, "prompt": prompt, "response": content, "valid": error is None,
                          "error": error, "max_tokens": max_tokens, "temperature": temperature})
            if error is None:
                return answer
            # usually cut off by max_tokens: retry with a larger budget and some sampling
            max_tokens = min(max_tokens * 2, self.cfg.max_tokens_cap)
            temperature = max(temperature, self.cfg.retry_temperature)
        raise SelectionError(f"No valid answer after {self.cfg.max_attempts} attempts ({error}); "
                             f"last output ends with {content[-300:]!r}")

    def _parse(self, answer, valid_ids, sentence, context):
        """Return (selected IDs, evidence per ID, grounding rejections per ID)."""
        if self.cfg.checklist:
            items = answer.get("checklist") or {}
            selected = [t for t in valid_ids if isinstance(items.get(t), dict) and items[t].get("present") is True]
            return selected, {t: {"evidence": str(items[t].get("evidence", ""))} for t in selected}, {}
        if not self.cfg.evidence_grounding:
            return list(dict.fromkeys(t for t in answer.get("selected_ids", []) if t in valid_ids)), {}, {}
        haystack = _squash(" ".join([sentence] + list(context or [])))
        selected, evidence, rejected = [], {}, {}
        for item in answer.get("selections", []):
            tid = item.get("technique_id") if isinstance(item, dict) else None
            if tid not in valid_ids or tid in evidence or tid in rejected:
                continue
            meta = {"evidence": str(item.get("evidence", "")), "action": str(item.get("action", "")),
                    "object": str(item.get("object", ""))}
            reasons = []
            span = _squash(meta["evidence"])
            if not span or span not in haystack:
                reasons.append("evidence span not verbatim in sentence/context")
            if item.get("is_background_or_historical"):
                reasons.append("background/historical only")
            if item.get("is_recommendation_or_detection"):
                reasons.append("recommendation/detection rule, not observed behavior")
            if item.get("is_negated_or_hypothetical"):
                reasons.append("negated or hypothetical")
            if not item.get("has_attacker_action", False):
                reasons.append("no concrete attacker action")
            if reasons:
                rejected[tid] = {**meta, "reasons": reasons}
            else:
                selected.append(tid)
                evidence[tid] = meta
        return selected, evidence, rejected

    def select(self, sentence, candidates, context=None, examples=None, hint_block=""):
        """Run the selection (and, if needed, the confusion-lookup call) for one sentence."""
        calls = []
        try:
            try:
                return self._select(sentence, candidates, context, examples, hint_block, calls)
            except ContextOverflow:
                # some "sentences" are whole tables: retry once with the sentence cut and no context
                try:
                    result = self._select(sentence[:SHORT_SENTENCE_CHARS], candidates, None, examples,
                                          hint_block, calls)
                except ContextOverflow as e:
                    raise SelectionError(f"Prompt too long even without context: {e}") from e
                result["shortened"] = True
                return result
        except SelectionError as e:
            e.calls = calls
            raise

    def _select(self, sentence, candidates, context, examples, hint_block, calls):
        valid_ids = [tid for tid, _ in candidates]
        ask = self.cfg.confusion_lookup
        prompt = self._prompt(sentence, candidates, context, examples, hint_block, ask, "")
        answer = self._complete(prompt, self._schema(valid_ids, ask), "selection", calls)
        result = {"calls": calls, "reasoning": answer.get("reasoning", "")}

        if ask:
            confused = list(dict.fromkeys(t for t in answer.get("confused_between", []) if t in valid_ids))
            confused = confused[: self.cfg.confusion_max_techniques]
            result["confusion"] = {"confused_between": confused,
                                   "first_answer": self._parse(answer, valid_ids, sentence, context)[0]}
            if len(confused) >= 2:
                with self._lock:
                    labeled = self.retriever.examples_for(sentence, confused, self.cfg.confusion_examples)
                result["confusion"]["examples"] = {t: [text for text, _ in exs] for t, exs in labeled.items()}
                if any(labeled.values()):
                    prompt = self._prompt(sentence, candidates, context, examples, hint_block, False,
                                          self._confusion_block(confused, labeled))
                    answer = self._complete(prompt, self._schema(valid_ids, False), "confusion", calls)
                    result["reasoning"] = answer.get("reasoning", "")

        result["selected"], result["evidence"], result["grounding_rejected"] = \
            self._parse(answer, valid_ids, sentence, context)
        return result

    # ---- documents ---------------------------------------------------------------

    def _sentence(self, doc, i, sentences, candidates, examples):
        """Select and verify one sentence; returns its trace."""
        t0 = time.perf_counter()
        sentence = sentences[i]
        w = self.cfg.context_window
        candidates = [(t, s) for t, s in candidates if s >= self.cfg.min_score and t in self.kb["techniques"]]
        context = sentences[max(0, i - w): i + w + 1] if w > 0 else None
        hint_block = self.hints.block([t for t, _ in candidates]) if self.hints else ""
        trace = {"doc": doc, "sentence_index": i, "sentence": sentence,
                 "candidates": [(t, round(s, 4)) for t, s in candidates],
                 "few_shot_examples": examples, "hints": hint_block}

        if candidates:
            try:
                result = self.select(sentence, candidates, context, examples, hint_block)
            except SelectionError as e:
                trace.update({"error": str(e), "calls": getattr(e, "calls", []),
                              "llm_calls": len(getattr(e, "calls", [])),
                              "seconds": round(time.perf_counter() - t0, 3)})
                self._emit(trace)
                raise
        else:
            result = {"selected": [], "evidence": {}, "grounding_rejected": {}, "reasoning": "", "calls": []}
        committed, rejected, nli_scores = [], [], {}
        for tid in result["selected"]:
            if self.judge is not None:
                with self._lock:
                    accepted, nli_scores[tid] = self.judge.check(sentence, tid)
                if not accepted:
                    rejected.append(tid)
                    continue
            committed.append(tid)

        trace.update({"selected": result["selected"], "evidence": result["evidence"],
                      "grounding_rejected": result["grounding_rejected"],
                      "committed": committed, "committed_scores": {t: dict(candidates)[t] for t in committed},
                      "rejected": rejected, "nli_scores": nli_scores,
                      "reasoning": result["reasoning"], "calls": result["calls"],
                      "llm_calls": len(result["calls"]),
                      "seconds": round(time.perf_counter() - t0, 3)})
        if "confusion" in result:
            trace["confusion"] = result["confusion"]
        if result.get("shortened"):
            trace["shortened"] = True
        self._emit(trace)
        return trace

    def _emit(self, trace):
        if self.trace_sink is not None:
            with self._sink_lock:
                self.trace_sink(trace)

    def run_document(self, doc, sentences):
        """Return ({technique: best retrieval score}, traces, timing)."""
        start = time.perf_counter()
        sentences = [s for s in sentences if len(s.split()) >= 5]
        candidate_rows = self.retriever.candidates(sentences)
        example_rows = (self.retriever.nearest_examples(sentences, self.cfg.few_shot_k)
                        if self.cfg.few_shot_k else [[] for _ in sentences])
        retrieval_seconds = time.perf_counter() - start

        jobs = [(doc, i, sentences, candidate_rows[i], example_rows[i]) for i in range(len(sentences))]
        if self.cfg.workers > 1:
            with ThreadPoolExecutor(self.cfg.workers) as pool:
                traces = list(pool.map(lambda job: self._sentence(*job), jobs))
        else:
            traces = [self._sentence(*job) for job in jobs]

        predicted = {}
        for trace in traces:
            for tid, score in trace["committed_scores"].items():
                predicted[tid] = max(predicted.get(tid, 0.0), score)
        timing = {"doc": doc, "sentences": len(sentences), "retrieval_seconds": round(retrieval_seconds, 3),
                  "seconds": round(time.perf_counter() - start, 3)}
        return predicted, traces, timing
