"""Run the pipeline on one dataset split and score it.

Example (the default configuration is the best AnnoCTR pipeline):
    python -m experiments.run --dataset annoctr --model Qwen/Qwen3.8-27B \
        --output-dir outputs/annoctr/qwen38/best

The LLM is served separately through an OpenAI-compatible endpoint (vLLM); see the README.
Writes to the output directory: run_manifest.json, metrics_<split>.json,
predictions_<split>.json, scores_<split>.json, traces_<split>.jsonl, timing_<split>.json,
examples.json, kb_snapshot.json and gold_snapshot.json.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

from cti2technique import datasets
from cti2technique.artifacts import RunDirectory, fingerprint, served_model
from cti2technique.config import PipelineConfig
from cti2technique.datasets import annoctr
from cti2technique.hints import hint_files
from cti2technique.kb import fold_to_parents, load_kb
from cti2technique.metrics import evaluate


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=sorted(datasets.ALL_DATASETS))
    p.add_argument("--split", default="test", help="evaluation split (AnnoCTR also has dev)")
    p.add_argument("--model", required=True, help="model name as served by the endpoint")
    p.add_argument("--base-url", default=PipelineConfig.llm_base_url)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--doc-limit", type=int, help="only the first N documents (for a quick preview)")
    p.add_argument("--fold", metavar="I/K",
                   help="run the train split's documents I, I+K, I+2K... (sorted by name); their sentences are "
                        "removed from the labeled examples, so each is processed like a test sentence")

    g = p.add_argument_group("labeled examples")
    g.add_argument("--examples-from", default="own", choices=datasets.EXAMPLE_SOURCES,
                   help="train splits used for everything learned from data (retrieval examples, few-shot, "
                        "confusion lookup, hints). own: the dataset's own; annoctr/tram/cti_hal: that "
                        "dataset's; others: the other two; all: all three merged; own-plus-rare: own, plus "
                        "the others for techniques with few own examples. Anything but own is a "
                        "cross-dataset experiment")
    g.add_argument("--rare-below", type=int, default=5,
                   help="with --examples-from own-plus-rare: add other datasets' examples for techniques "
                        "with fewer own examples than this")

    g = p.add_argument_group("knowledge base")
    g.add_argument("--mobile", action="store_true", help="add Mobile ATT&CK techniques")
    g.add_argument("--ics", action="store_true", help="add ICS ATT&CK techniques")
    g.add_argument("--subtechniques", action="store_true",
                   help="predict and score sub-techniques as techniques of their own (default: parent level); "
                        "metrics_<split>.json also has the same run folded to parent level")
    g.add_argument("--technique-list", metavar="JSON",
                   help="restrict the knowledge base to the technique IDs in this JSON list (gold unchanged), "
                        "e.g. cti2technique/resources/sok_prediction_space.json")
    g.add_argument("--closed-set", action="store_true",
                   help="AnnoCTR only: restrict techniques and gold to the 118-ID vocabulary of the SoK "
                        "experiments (add --mobile to include its two Mobile techniques)")

    g = p.add_argument_group("pipeline components")
    g.add_argument("--context-window", type=int, default=PipelineConfig.context_window)
    g.add_argument("--hide-scores", action="store_true",
                   help="list candidates without their retrieval scores (same order)")
    g.add_argument("--no-prompt-rules", action="store_true",
                   help="drop the cardinality, active-adversary and recon rules from the prompt")
    g.add_argument("--drop-rule", action="append", default=[], choices=["cardinality", "active", "recon"],
                   help="drop one of the prompt rules (repeatable)")
    g.add_argument("--checklist", action="store_true",
                   help="ask present/absent for every candidate instead of picking 0-3 of them")
    g.add_argument("--few-shot", type=int, default=0, metavar="K", help="show K similar labeled examples")
    g.add_argument("--few-shot-unlabeled", action="store_true",
                   help="take the few-shot examples from all train sentences, "
                        "shown with their techniques or 'none'")
    g.add_argument("--hints", action="store_true",
                   help="add fixed pair hints when both techniques of a pair are candidates "
                        "(cti2technique/resources/hints/<dataset>.json of the --examples-from datasets)")
    g.add_argument("--no-confusion-lookup", action="store_true")
    g.add_argument("--confusion-examples", type=int, default=PipelineConfig.confusion_examples)
    g.add_argument("--full-examples", action="store_true",
                   help="show few-shot and confusion lookup examples whole instead of cut at 150 / 200 characters")
    g.add_argument("--evidence-grounding", action="store_true")
    g.add_argument("--nli-judge", action="store_true")
    g.add_argument("--nli-threshold", type=float, default=PipelineConfig.nli_threshold)
    g.add_argument("--nli-device", type=int, help="GPU index for the NLI model (-1 for CPU)")

    g = p.add_argument_group("generation and retrieval")
    g.add_argument("--max-tokens", type=int, default=PipelineConfig.max_tokens)
    g.add_argument("--temperature", type=float, default=PipelineConfig.temperature)
    g.add_argument("--workers", type=int, default=1,
                   help="sentences sent to the LLM concurrently (1 gives undisturbed per-sentence timing)")
    g.add_argument("--top-k", type=int, default=PipelineConfig.top_k, help="candidate techniques per sentence")
    g.add_argument("--no-score-bonus", action="store_true",
                   help="score a technique by its best matching vector only")
    g.add_argument("--max-examples-per-technique", type=int, default=PipelineConfig.max_examples_per_technique,
                   help="labeled examples indexed per technique for retrieval")
    g.add_argument("--retrieval-cache-dir", default=PipelineConfig.retrieval_cache_dir)
    g.add_argument("--embedding-device", default=PipelineConfig.device)
    return p.parse_args(argv)


def make_config(args):
    return PipelineConfig(
        llm_name=args.model, llm_base_url=args.base_url, output_dir=args.output_dir,
        include_mobile=args.mobile, include_ics=args.ics, subtechniques=args.subtechniques,
        few_shot_chars=None if args.full_examples else PipelineConfig.few_shot_chars,
        confusion_chars=None if args.full_examples else PipelineConfig.confusion_chars,
        context_window=args.context_window, show_scores=not args.hide_scores,
        checklist=args.checklist, prompt_rules=not args.no_prompt_rules, drop_rules=tuple(args.drop_rule), workers=args.workers,
        few_shot_k=args.few_shot, few_shot_unlabeled=args.few_shot_unlabeled,
        confusion_lookup=not args.no_confusion_lookup, confusion_examples=args.confusion_examples,
        evidence_grounding=args.evidence_grounding, nli_judge=args.nli_judge,
        nli_threshold=args.nli_threshold, nli_device=args.nli_device,
        max_tokens=args.max_tokens, temperature=args.temperature,
        top_k=args.top_k, score_bonus=not args.no_score_bonus,
        max_examples_per_technique=args.max_examples_per_technique,
        retrieval_cache_dir=args.retrieval_cache_dir, device=args.embedding_device,
    )


def _summary(values):
    return {"mean": round(statistics.fmean(values), 3), "median": round(statistics.median(values), 3)} if values else None


def timing_summary(doc_timings, sentence_traces, setup_seconds, workers):
    import torch
    sentence_seconds = [t["seconds"] for t in sentence_traces]
    calls = [t["llm_calls"] for t in sentence_traces]
    return {
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "setup_seconds": round(setup_seconds, 1),
        "documents": len(doc_timings),
        "sentences": len(sentence_traces),
        "total_seconds": round(sum(t["seconds"] for t in doc_timings), 1),
        "seconds_per_document": _summary([t["seconds"] for t in doc_timings]),
        "seconds_per_sentence": _summary(sentence_seconds),
        "llm_calls": sum(calls),
        "llm_calls_per_sentence": round(sum(calls) / len(calls), 3) if calls else None,
        "concurrent_sentences": workers,
    }


def main(argv=None):
    args = parse_args(argv)
    setup_start = time.perf_counter()
    dataset = datasets.get(args.dataset)
    if args.split not in dataset.SPLITS:
        raise SystemExit(f"--split {args.split!r} is not a split of {args.dataset}")
    if (args.split == dataset.TRAIN_SPLIT) != bool(args.fold):
        raise SystemExit(f"the {dataset.TRAIN_SPLIT} split holds the labeled examples: run it only with --fold, "
                         "and --fold only on it")
    if args.closed_set and args.subtechniques:
        raise SystemExit("--closed-set uses the SoK's parent-level vocabulary; drop --subtechniques")
    if args.closed_set and args.technique_list:
        raise SystemExit("--closed-set and --technique-list both set the knowledge base; choose one")
    if args.closed_set and args.dataset != "annoctr":
        raise SystemExit("--closed-set is only defined for AnnoCTR")
    if args.few_shot_unlabeled and not args.few_shot:
        raise SystemExit("--few-shot-unlabeled needs --few-shot K")
    if args.checklist and args.evidence_grounding:
        raise SystemExit("--checklist and --evidence-grounding use different answer formats; choose one")

    try:
        sources = datasets.source_datasets(args.dataset, args.examples_from)
        files = hint_files(sources) if args.hints else []
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    cfg = make_config(args)
    cfg.hints_path = ",".join(files)
    run = RunDirectory(cfg, args)

    docs = dataset.load_docs(args.split)
    gold = dataset.load_gold(args.split, subtechniques=args.subtechniques)
    if args.fold:
        i, k = (int(x) for x in args.fold.split("/"))
        docs = {d: s for n, (d, s) in enumerate(sorted(docs.items())) if n % k == i}
        gold = {d: g for d, g in gold.items() if d in docs}
    label_space = annoctr.closed_set_vocabulary() if args.closed_set else None
    if label_space is not None:
        gold = {d: {"techniques": [t for t in g["techniques"] if t in label_space]} for d, g in gold.items()}
    eval_sentences = [s for sentences in docs.values() for s in sentences]
    if args.doc_limit:
        docs = dict(sorted(docs.items())[: args.doc_limit])
        gold = {d: g for d, g in gold.items() if d in docs}

    if args.technique_list:
        with open(args.technique_list) as f:
            label_space = set(json.load(f))
    kb = load_kb(cfg, label_space)
    examples, example_stats = datasets.build_examples(args.dataset, args.examples_from, args.rare_below,
                                                      exclude_sentences=eval_sentences,
                                                      subtechniques=args.subtechniques)

    from cti2technique.hints import PairHints
    from cti2technique.nli import NLIJudge
    from cti2technique.pipeline import Pipeline
    from cti2technique.retrieval import Retriever
    shots, shot_stats = None, None
    if cfg.few_shot_unlabeled:
        try:
            shots, shot_stats = datasets.build_train_sentences(args.dataset, args.examples_from,
                                                                exclude_sentences=eval_sentences,
                                                                subtechniques=args.subtechniques)
        except ValueError as e:
            raise SystemExit(str(e))
    retriever = Retriever(cfg, kb, examples, with_examples=bool(cfg.few_shot_k or cfg.confusion_lookup), shots=shots)
    judge = NLIJudge(kb, cfg.nli_threshold, cfg.nli_device) if cfg.nli_judge else None
    hints = PairHints(files) if files else None
    trace_file = open(run.path / f"traces_{args.split}.jsonl", "w")

    def write_trace(trace):
        trace_file.write(json.dumps(trace) + "\n")
        trace_file.flush()

    pipeline = Pipeline(cfg, kb, retriever, judge=judge, hints=hints, trace_sink=write_trace)

    run.write("kb_snapshot.json", kb)
    run.write("gold_snapshot.json", {args.split: gold})
    run.write("examples.json", examples)
    if shots is not None:
        run.write("few_shot_sentences.json", shots)
    run.manifest.update({
        "dataset": args.dataset, "split": args.split, "served_model": served_model(pipeline.client),
        "documents": sorted(docs), "documents_hash": fingerprint(docs),
        "kb_hash": fingerprint(kb), "gold_hash": fingerprint(gold),
        "examples": {**example_stats, "hash": fingerprint(examples)}, "retrieval": retriever.identity,
        "label_space": sorted(label_space) if label_space is not None else None,
        "few_shot_sentences": {**shot_stats, "hash": fingerprint(shots)} if shots is not None else None,
    })
    run.save()
    setup_seconds = time.perf_counter() - setup_start

    scores, predictions, doc_timings, sentence_traces = {}, {}, [], []
    with trace_file:
        for n, (doc, sentences) in enumerate(sorted(docs.items()), 1):
            print(f"[{n}/{len(docs)}] {doc}", flush=True)
            doc_scores, traces, timing = pipeline.run_document(doc, sentences)
            scores[doc] = doc_scores
            predictions[doc] = sorted(doc_scores)
            doc_timings.append(timing)
            sentence_traces += [{"seconds": t["seconds"], "llm_calls": t["llm_calls"]} for t in traces]

    metrics = evaluate(gold, predictions)
    if args.subtechniques:
        parent_gold = {d: {"techniques": t} for d, t in fold_to_parents(
            {d: g["techniques"] for d, g in gold.items()}).items()}
        metrics["parent_level"] = evaluate(parent_gold, fold_to_parents(predictions))
    metrics["timing"] = timing_summary(doc_timings, sentence_traces, setup_seconds, cfg.workers)
    metrics["examples"] = example_stats
    run.write(f"predictions_{args.split}.json", predictions)
    run.write(f"scores_{args.split}.json", scores)
    run.write(f"timing_{args.split}.json", doc_timings)
    run.write(f"metrics_{args.split}.json", metrics)
    run.complete()

    t = metrics["timing"]
    print(f"\n{args.dataset} {args.split}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
          f"micro-F1={metrics['micro_f1']:.3f} macro-F1={metrics['macro_f1']:.3f}")
    if args.subtechniques:
        m = metrics["parent_level"]
        print(f"folded to parent level: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"micro-F1={m['micro_f1']:.3f} macro-F1={m['macro_f1']:.3f}")
    print(f"time: {t['seconds_per_document']['mean']}s/document, {t['seconds_per_sentence']['mean']}s/sentence, "
          f"{t['llm_calls_per_sentence']} LLM calls/sentence")


if __name__ == "__main__":
    main()
