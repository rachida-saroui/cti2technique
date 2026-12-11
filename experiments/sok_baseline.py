"""SoK's prompt-based generative baselines (Büchel et al., Table 9) with our models.

Runs SoK's own code for the prompts, the answer parsing and the per-document scores:
the four prompt-based methods (raw, FSP, RAG, RAG+FSP), sentence level, on SoK's AnnoCTR
and TRAM2 test files. Only the LLM changes; decoding follows SoK (greedy, 256 new tokens,
repetition penalty 1.2). Qwen3.8's thinking is turned off, as SoK's Llama does not think.

RAG ranks ATT&CK entries by Euclidean distance between gte-Qwen2-7B-instruct embeddings.
SoK stored the entry embeddings (rag_db_qwen.csv, made with Ollama); the sentence
embeddings are made here with the Hugging Face model (--embed, before vLLM starts).

    python experiments/sok_baseline.py --embed --out RAG_DIR
    python experiments/sok_baseline.py --generate --model NAME --base-url URL --rag-dir RAG_DIR --out DIR
    python experiments/sok_baseline.py --score --out DIR
"""
import argparse
import gzip
import json
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd

SOK_DIR = os.environ.get("SOK_DIR", "data/sok/generation")
if not os.path.isdir(os.path.join(SOK_DIR, "finetuning")):
    sys.exit(f"Büchel et al.'s generation code not found in {SOK_DIR} (set SOK_DIR); see paper/README.md")
sys.path.insert(0, SOK_DIR)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # cti2technique, for --retrieve-ours
sys.modules["ollama_api"] = types.ModuleType("ollama_api")  # rag.py imports it; embeddings are made here
import llm_response  # noqa: E402
import mitre  # noqa: E402
from database import label_split  # noqa: E402
from finetuning.cti_datasets.tram import tram_classes as tram  # noqa: E402
from finetuning import test_helper as th  # noqa: E402

SYSTEM = "You are a Cyber Security Expert who finds MITRE ATT&CK framework concepts in CTI Reports."
METHODS = {"raw": (False, False), "fsp": (False, True), "rag": (True, False), "rag_fsp": (True, True)}
DATASETS = {"annoctr": "finetuning/cti_datasets/bosch/bosch_cti_test_ds.json",
            "tram": "finetuning/cti_datasets/tram/official_sok_split/test_split.json"}
EMBEDDER = "Alibaba-NLP/gte-Qwen2-7B-instruct"
N_BEST = 100  # rag.get_best_text_embeddings default


def read(path):
    """Open a text file, or its gzipped copy as stored in runs/."""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    return open(path)


def load_docs(ds):
    """(doc id, sentences, gold) per test document, split as in SoK's finetuning_test.py."""
    df = pd.read_json(os.path.join(SOK_DIR, DATASETS[ds]))
    docs = []
    for i, row in df.iterrows():
        if ds == "annoctr":
            docs.append((f"annoctr_{i}", th.create_subsequences(row["cti_report"]), list(row["mitre_ids"])))
        else:
            docs.append((row["doc_title"], list(row["cti_report"]), row["label"]))
    return docs


def units(ds):
    for doc, sentences, _ in load_docs(ds):
        for j, s in enumerate(sentences):
            if s != "":
                yield doc, j, s


def mitre_table():
    return th.read_rag_db(os.path.join(SOK_DIR, "database/rag_db_qwen.csv"))


def embed(out):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER, dtype=torch.bfloat16).cuda().eval()

    def encode(texts, eos, bidirectional):
        # Last-token pooling, no normalization (SoK's stored vectors have norms around 200).
        # gte-Qwen2 was trained without a causal mask; a 4D mask of the padding alone gives that.
        if eos:
            texts = [t + tok.eos_token for t in texts]
        vecs = []
        for k in range(0, len(texts), 16):
            batch = tok(texts[k:k + 16], padding=True, truncation=True, max_length=8192, return_tensors="pt")
            batch = {n: t.cuda() for n, t in batch.items()}
            mask = batch["attention_mask"]
            if bidirectional:
                keep = mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1).bool()
                mask = torch.zeros(keep.shape, dtype=torch.bfloat16, device=keep.device)
                mask = mask.masked_fill(~keep, torch.finfo(torch.bfloat16).min)
            with torch.inference_mode():
                h = model(input_ids=batch["input_ids"], attention_mask=mask).last_hidden_state
            if tok.padding_side == "right":
                last = batch["attention_mask"].sum(1) - 1
            else:
                last = torch.full((h.shape[0],), h.shape[1] - 1, device=h.device)
            vecs.append(h[torch.arange(h.shape[0]), last].float().cpu().numpy())
        return np.concatenate(vecs)

    table = mitre_table()
    stored = np.stack(table["embedding"].values)
    # Can the stored entry vectors be reproduced? The text SoK embedded is not in the code; try candidates.
    texts = {"name": lambda r: r["name"], "description": lambda r: r["description"],
             "name - description": lambda r: f"{r['name']} - {r['description']}"}
    sample = list(range(0, len(table), 150))
    checks = []
    for name, text in texts.items():
        for eos in (False, True):
            for bidir in (False, True):
                v = encode([text(table.iloc[i]) for i in sample], eos, bidir)
                cos = (v * stored[sample]).sum(1) / np.linalg.norm(v, axis=1) / np.linalg.norm(stored[sample], axis=1)
                checks.append((cos.mean(), name, eos, bidir))
                print(f"entry check ({name}, eos={eos}, bidirectional={bidir}): "
                      f"cosine mean {cos.mean():.4f} min {cos.min():.4f}, "
                      f"norm {np.linalg.norm(v, axis=1).mean():.1f} vs stored {np.linalg.norm(stored[sample], axis=1).mean():.1f}",
                      flush=True)
    best, name, eos, bidir = max(checks)
    if best < 0.98:
        # Not reproducible: embed the entries here too, so both sides come from the same model.
        print(f"re-embedding the entries ({name}, eos={eos}, bidirectional={bidir})", flush=True)
        stored = encode([texts[name](r) for _, r in table.iterrows()], eos, bidir)
        np.save(os.path.join(out, "entries.npy"), stored)
    with open(os.path.join(out, "embedding.json"), "w") as f:
        json.dump({"best_cosine_to_stored": float(best), "entry_text": name, "eos": eos, "bidirectional": bidir,
                   "entries": "re-embedded" if best < 0.98 else "SoK rag_db_qwen.csv"}, f, indent=1)

    for ds in DATASETS:
        us = list(units(ds))
        v = encode([s for _, _, s in us], eos, bidir)
        dist = np.concatenate([np.linalg.norm(v[k:k + 128, None, :] - stored[None, :, :], axis=2)
                               for k in range(0, len(v), 128)])
        top = np.argsort(dist, axis=1)[:, :N_BEST]
        with open(os.path.join(out, f"rag_{ds}.jsonl"), "w") as f:
            for (doc, j, _), idx, d in zip(us, top, dist):
                f.write(json.dumps({"doc": doc, "i": j, "closest": [[int(k), float(d[k])] for k in idx]}) + "\n")
        print(f"{ds}: embedded {len(us)} sentences", flush=True)


def retrieve_ours(out):
    """Our pipeline's retrieval (cti2technique.retrieval, default config, in-dataset pool) on SoK's
    sentences, written in the --embed format so SoK's RAG prompt shows our candidates instead."""
    from cti2technique import datasets
    from cti2technique.config import PipelineConfig
    from cti2technique.kb import load_kb
    from cti2technique.retrieval import Retriever

    cfg = PipelineConfig()
    kb = load_kb(cfg, None)
    table = mitre_table()
    row_of = {tid: k for k, tid in zip(table.index, table["ID"])}
    for ds in DATASETS:
        # Our retrieval returns parent techniques; SoK's TRAM2 labels include sub-techniques
        # (e.g. T1059.003), so each parent also brings its sub-techniques from the label set, in place.
        labels = label_split.BOSCH_TECHNIQUES_LABELS if ds == "annoctr" else tram.TRAM_CLASSES
        subs = {}
        for t in labels:
            if "." in t:
                subs.setdefault(t.split(".")[0], []).append(t)
        eval_sentences = [s for ss in datasets.get(ds).load_docs("test").values() for s in ss]
        pool, _ = datasets.build_pool(ds, "in", 5, exclude_sentences=eval_sentences)
        retriever = Retriever(cfg, kb, pool)
        us = list(units(ds))
        missing = set()
        with open(os.path.join(out, f"rag_{ds}.jsonl"), "w") as f:
            for (doc, j, _), cands in zip(us, retriever.candidates([s for _, _, s in us])):
                cands = [(x, s) for t, s in cands for x in [t] + sorted(subs.get(t, []))]
                missing |= {t for t, _ in cands if t not in row_of}
                closest = [[int(row_of[t]), float(s)] for t, s in cands if t in row_of]
                f.write(json.dumps({"doc": doc, "i": j, "closest": closest}) + "\n")
        print(f"{ds}: {len(us)} sentences, top {cfg.top_k} candidates each; "
              f"not in SoK's table (dropped): {sorted(missing)}", flush=True)
    with open(os.path.join(out, "embedding.json"), "w") as f:
        json.dump({"retrieval": "cti2technique", "embedding_model": cfg.embedding_model, "top_k": cfg.top_k}, f, indent=1)


def prompt(ds, method, sentence, closest, table, rag_entries=5, open_set=False):
    rag, few_shot = METHODS[method]
    is_bosch = ds == "annoctr"
    if not rag:
        return mitre.create_mitre_sentence_based_prompt(sentence, few_shot=few_shot, only_techniques=is_bosch)
    labels = label_split.BOSCH_TECHNIQUES_LABELS if is_bosch else tram.TRAM_CLASSES
    if open_set:
        # Nearest techniques and sub-techniques of all of ATT&CK, as for our pipeline; the label
        # set is applied only when scoring. SoK's table also holds groups, software and other
        # entries, which are left out. is_bosch=True with no label_to_limit skips both of SoK's
        # filters and keeps the same wording ("Technique") for both datasets.
        is_bosch, labels = True, None
        closest = [(k, d) for k, d in closest if table.at[k, "ID"].startswith("T")]
    closest = [{"index": k, "distance": d} for k, d in closest]
    return mitre.create_mitre_sentence_based_rag_prompt(sentence=sentence, closest_embeddings=closest,
                                                        mitre_table=table, rag_entries=rag_entries,
                                                        few_shot=few_shot, is_bosch=is_bosch,
                                                        label_to_limit=labels)


def generate(args):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="none", timeout=600)
    table = mitre_table()
    for ds in args.datasets:
        rag = {}
        with read(os.path.join(args.rag_dir, f"rag_{ds}.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                rag[(r["doc"], r["i"])] = r["closest"]
        for method in args.methods:
            path = os.path.join(args.out, f"responses_{ds}_{method}.jsonl")
            done = set()
            if os.path.exists(path):
                with open(path) as f:
                    done = {(r["doc"], r["i"]) for r in map(json.loads, f)}
            todo = [u for u in units(ds) if (u[0], u[1]) not in done]
            print(f"{ds} {method}: {len(todo)} sentences to do ({len(done)} done)", flush=True)

            def call(u):
                doc, j, s = u
                p = prompt(ds, method, s, rag[(doc, j)], table, args.rag_entries, args.open_set)
                r = client.chat.completions.create(
                    model=args.model, temperature=0, top_p=1, max_tokens=256,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                    extra_body={"repetition_penalty": 1.2,
                                "chat_template_kwargs": {"enable_thinking": False}})
                return {"doc": doc, "i": j, "prompt": p, "response": r.choices[0].message.content or "",
                        "finish": r.choices[0].finish_reason}

            with open(path, "a") as f, ThreadPoolExecutor(args.workers) as pool:
                for k, rec in enumerate(pool.map(call, todo)):
                    f.write(json.dumps(rec) + "\n")
                    if k % 500 == 0:
                        f.flush()
                        print(f"  {k}/{len(todo)}", flush=True)


def parent(tid):
    return tid.split(".")[0]


def score(args):
    """SoK's per-document scores (finetuning_test.py), from the saved responses.

    level "sok" is their scoring as is (TRAM2 mixes parents and 24 sub-techniques); level
    "parent" folds gold, predictions and the label set to parent techniques, the level our
    pipeline is scored at by default."""
    table = mitre_table()
    rows = []
    for ds in DATASETS:
        docs = load_docs(ds)
        for method in METHODS:
            path = os.path.join(args.out, f"responses_{ds}_{method}.jsonl")
            if not os.path.exists(path) and not os.path.exists(path + ".gz"):
                continue
            resp = {}
            with read(path) as f:
                for r in map(json.loads, f):
                    resp[(r["doc"], r["i"])] = r["response"]
            per_doc, raw = [], {}
            for doc, sentences, gold in docs:
                keys = [(doc, j) for j, s in enumerate(sentences) if s != ""]
                if any(k not in resp for k in keys):
                    continue
                text = "".join(resp[k] for k in keys)
                by_name = llm_response.replaceNametoID(table, text)
                by_id = llm_response.extract_mitre_ids(table, text)
                raw[doc] = {"by_name": by_name, "by_id": by_id}
                if ds == "annoctr":
                    labels = label_split.BOSCH_TECHNIQUES_LABELS
                    gold = [x for x in gold if x in labels]
                    by_name = [x for x in by_name if x in labels]
                    by_id = [x for x in by_id if x in labels]
                else:
                    gold = list(set(chain.from_iterable(gold)))
                    by_name = [x for x in by_name if x in tram.TRAM_CLASSES]
                    by_id = [x for x in by_id if x in tram.TRAM_CLASSES]
                per_doc.append({"doc": doc, "gold": sorted(set(gold)), "by_name": sorted(set(by_name)),
                                "by_id": sorted(set(by_id))})
            if not per_doc:
                continue
            with open(os.path.join(args.out, f"predictions_{ds}_{method}.json"), "w") as f:
                json.dump(per_doc, f, indent=1)
            # Parent level: before the label filter, so a predicted parent whose sub-technique is
            # a label (T1059 for T1059.003) counts; the label set is folded the same way.
            labels = label_split.BOSCH_TECHNIQUES_LABELS if ds == "annoctr" else tram.TRAM_CLASSES
            parent_labels = {parent(t) for t in labels}
            per_doc_parent = [{"doc": d["doc"], "gold": sorted({parent(t) for t in d["gold"]}),
                               **{k: sorted({parent(t) for t in raw[d["doc"]][k]} & parent_labels)
                                  for k in ("by_name", "by_id")}} for d in per_doc]
            with open(os.path.join(args.out, f"predictions_{ds}_{method}_parent.json"), "w") as f:
                json.dump(per_doc_parent, f, indent=1)
            for level, docs_ in (("sok", per_doc), ("parent", per_doc_parent)):
                for parse in ("by_id", "by_name"):
                    m = np.array([llm_response.calculate_metrics(d[parse], d["gold"]) for d in docs_])
                    rows.append({"dataset": ds, "method": method, "level": level, "parse": parse,
                                 "docs": len(docs_), "f1": m[:, 0].mean(), "precision": m[:, 1].mean(),
                                 "recall": m[:, 2].mean()})
    out = pd.DataFrame(rows)
    out[["f1", "precision", "recall"]] = (100 * out[["f1", "precision", "recall"]]).round(1)
    out.to_csv(os.path.join(args.out, "scores_sok.csv"), index=False)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--retrieve-ours", action="store_true",
                    help="write rag_<dataset>.jsonl from our pipeline's retrieval instead of --embed")
    ap.add_argument("--rag-dir", help="where --embed or --retrieve-ours wrote rag_<dataset>.jsonl")
    ap.add_argument("--open-set", action="store_true",
                    help="RAG prompts list the nearest entries of all ATT&CK, not only the dataset's labels")
    ap.add_argument("--rag-entries", type=int, default=5,
                    help="SoK's rag_entries; their loop keeps rag_entries + 1 entries after the label filter")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.embed:
        embed(args.out)
    if args.retrieve_ours:
        retrieve_ours(args.out)
    if args.generate:
        generate(args)
    if args.score:
        score(args)


if __name__ == "__main__":
    main()
