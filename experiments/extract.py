"""Extract ATT&CK techniques from your own report (PDF, text or Markdown).

    python -m experiments.extract report.pdf --model Qwen/Qwen3.8-27B --output techniques.json

Needs a running LLM endpoint (see the README) and data/enterprise-attack.json. Labeled
examples for retrieval and the confusion lookup come from a benchmark's train split
(--examples, default AnnoCTR); with --examples none only the ATT&CK descriptions are used.
"""
import argparse
import json

from cti2technique import datasets
from cti2technique.config import PipelineConfig
from cti2technique.kb import load_kb
from cti2technique.reports import read_report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("report")
    p.add_argument("--model", required=True, help="model name as served by the endpoint")
    p.add_argument("--base-url", default=PipelineConfig.llm_base_url)
    p.add_argument("--examples", default="annoctr", choices=sorted(datasets.DATASETS) + ["none"])
    p.add_argument("--subtechniques", action="store_true", help="report sub-techniques (default: parent level)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=PipelineConfig.max_tokens)
    p.add_argument("--temperature", type=float, default=PipelineConfig.temperature)
    p.add_argument("--output", help="write techniques and the full sentence trace to this JSON file")
    args = p.parse_args(argv)

    cfg = PipelineConfig(llm_name=args.model, llm_base_url=args.base_url, workers=args.workers,
                         max_tokens=args.max_tokens, temperature=args.temperature,
                         subtechniques=args.subtechniques)
    sentences = read_report(args.report)
    kb = load_kb(cfg)
    examples = [] if args.examples == "none" else datasets.get(args.examples).labeled_examples(subtechniques=args.subtechniques)

    from cti2technique.pipeline import Pipeline
    from cti2technique.retrieval import Retriever
    retriever = Retriever(cfg, kb, examples, with_examples=bool(examples))
    if not examples:
        cfg.confusion_lookup = False
    scores, traces, timing = Pipeline(cfg, kb, retriever).run_document(args.report, sentences)

    found = {}
    for trace in traces:
        for tid in trace["committed"]:
            found.setdefault(tid, []).append(trace["sentence"])
    techniques = [{"id": tid, "name": kb["techniques"][tid]["name"], "sentences": found[tid]}
                  for tid in sorted(found)]

    print(f"{len(sentences)} sentences, {len(techniques)} techniques, {timing['seconds']:.0f} s")
    for t in techniques:
        print(f"\n{t['id']}  {t['name']}")
        for s in t["sentences"]:
            print(f"    - {s}")
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"report": args.report, "techniques": techniques, "timing": timing,
                       "traces": traces}, f, indent=2)


if __name__ == "__main__":
    main()
