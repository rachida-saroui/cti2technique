"""Write a disambiguation hint for each mined technique pair with an LLM.

The prompt gives the two techniques' ATT&CK descriptions and, for each, the first train
example labeled with it in the same dataset the pairs were mined from. No test data is used.

    python -m experiments.generate_hints --model Qwen/Qwen3.8-27B \
        --pairs cti2technique/resources/hints/annoctr_pairs.json --output hints.json
"""
import argparse
import json

from openai import OpenAI

from cti2technique.config import PipelineConfig
from cti2technique import datasets
from cti2technique.kb import load_kb

PROMPT = """You are writing a short disambiguation note for two MITRE ATT&CK techniques that a detection pipeline sometimes confuses. Follow this EXACT style:

"{tid_a} ({name_a}) vs {tid_b} ({name_b}): <one sentence on how they relate/differ at a high level>. Key rule: <a concrete, checkable rule someone could apply to a sentence to decide which one applies>."

TECHNIQUE A: {tid_a} -- {name_a}
{desc_a}
{example_a}

TECHNIQUE B: {tid_b} -- {name_b}
{desc_b}
{example_b}

Write ONLY the disambiguation hint in the exact style shown above (starting with "{tid_a} ({name_a}) vs {tid_b} ({name_b}):"). Be concrete and specific -- the rule must be something a reader could actually check against a sentence's wording, not vague. 2-4 sentences total. Respond with JSON: {{"hint": "..."}}.
"""
SCHEMA = {"type": "object", "properties": {"hint": {"type": "string"}}, "required": ["hint"]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=PipelineConfig.llm_base_url)
    p.add_argument("--dataset", default="annoctr", choices=("annoctr", "tram", "cti_hal"),
                   help="dataset whose train examples are shown (the one the pairs come from)")
    p.add_argument("--pairs", default="cti2technique/resources/hints/annoctr_pairs.json")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    kb = load_kb(PipelineConfig())["techniques"]
    example = {}
    for text, tids in datasets.get(args.dataset).labeled_examples():
        for tid in tids:
            example.setdefault(tid, text)
    with open(args.pairs) as f:
        pairs = json.load(f)
    pairs = pairs["pairs"] if isinstance(pairs, dict) else pairs

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    hints = []
    for n, entry in enumerate(pairs, 1):
        a, b = entry["pair"]
        fields = {}
        for key, tid in (("a", a), ("b", b)):
            fields.update({f"tid_{key}": tid, f"name_{key}": kb[tid]["name"], f"desc_{key}": kb[tid]["desc"],
                           f"example_{key}": f'Train example: "{example[tid]}"' if tid in example else ""})
        response = client.chat.completions.create(
            model=args.model, messages=[{"role": "user", "content": PROMPT.format(**fields)}],
            response_format={"type": "json_schema", "json_schema": {"name": "hint", "schema": SCHEMA}},
            temperature=0.0, max_tokens=300)
        hint = json.loads(response.choices[0].message.content)["hint"]
        hints.append({"pair": [a, b], "hint": hint})
        print(f"[{n}/{len(pairs)}] {a} vs {b}: {hint[:100]}", flush=True)

    with open(args.output, "w") as f:
        json.dump(hints, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
