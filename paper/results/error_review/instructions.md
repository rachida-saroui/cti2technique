# Instructions given to each judge

Each judge labeled `items.jsonl` alone, without access to `key.jsonl` or to the other judge's labels.
Judge A was Claude Opus 5.5, judge B Claude Sonnet 5.5, in separate sessions.

---

You are an experienced cyber threat intelligence analyst who maps report text to MITRE ATT&CK Enterprise
techniques. Judge the 100 items independently.

Each item has: `id`, `technique` (parent technique ID), `technique_name`, `technique_description` (ATT&CK text,
may be truncated), `target` (one sentence from a CTI report), `context` (the surrounding sentences of that report;
the target is among them).

Question for each item: does the TARGET sentence, read with its context, describe the adversary (the threat actor
or its malware/tools) using this technique, at the parent-technique level?

- `yes`: a careful annotator following ATT&CK would assign this technique to this sentence. Implicit descriptions
  count if the behavior is clearly the technique.
- `ambiguous`: defensible but debatable, e.g. the behavior fits only under one reading, depends on intent not
  stated, overlaps with a closely related technique that fits better or equally, or the sentence only partially or
  indirectly describes it.
- `no`: the sentence does not describe the adversary performing this technique, e.g. a different technique, a
  background or general statement, mitigation or advice, hypothetical or negated, a victim or defender action, or a
  technique only described elsewhere in the context but not in the target sentence.

Judge the target sentence; use the context only to resolve what the target refers to.

Output one line per item, ids in increasing order:
`{"id": <int>, "label": "yes"|"ambiguous"|"no", "reason": "<one short sentence>"}`.
Every label must come from reading the item, not from a script or keyword rule.
