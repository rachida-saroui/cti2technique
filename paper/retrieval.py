"""Retrieval recall@k before LLM selection (Figure 2 of the paper), no LLM involved.

    python -m paper.retrieval traces Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Embedding-4B [--runs runs]

"traces" reads ATTACK-BERT's candidates from the default Qwen3.8 runs. Other encoders index
the same texts (the run's KB and saved example pool, checked against its manifest) with the
same settings. Only gold annotations that can be placed on a processed sentence and whose
technique is in the knowledge base are counted.
"""
import argparse
import json
import os
import re
from collections import defaultdict
from dataclasses import replace

import numpy as np

from cti2technique.artifacts import fingerprint
from cti2technique.config import PipelineConfig
from cti2technique.datasets import annoctr, cti_hal, tram
from cti2technique.datasets.common import normalize
from cti2technique.kb import load_kb, parent_id
from cti2technique.retrieval import EmbeddingCache, Retriever
from paper.common import DATASETS, traces

KS = (1, 5, 10, 20)
# Qwen3-Embedding encodes queries with a task instruction and documents without one
QWEN_QUERY = ("Instruct: Given a sentence from a cyber threat intelligence report, retrieve the "
              "MITRE ATT&CK technique it describes\nQuery: ")


def gold_tram():
    rows = tram._rows(tram.PATH)
    titles = tram._split_titles("test", rows)
    docs = tram.load_docs("test")
    gold = defaultdict(set)
    for r in rows:
        s = r["sentence"].strip()
        if r["doc_title"] in titles and r.get("labels") and s in docs.get(r["doc_title"], []):
            gold[r["doc_title"], docs[r["doc_title"]].index(s)].update(parent_id(t) for t in r["labels"])
    return docs, gold


def gold_cti_hal():
    data = cti_hal._load(cti_hal.PATH)
    docs = cti_hal.load_docs("test")
    gold = defaultdict(set)
    for doc, sentences in docs.items():
        norm = [normalize(s) for s in sentences]
        for phrase, tid in data["annotations"][doc]:
            phrase = normalize(phrase)
            i = next((i for i, s in enumerate(norm) if phrase and phrase in s), None)
            if i is not None:
                gold[doc, i].add(tid)
    return docs, gold


def gold_annoctr():
    # a mention is placed by 60 characters of context on each side, compared without spaces
    docs = annoctr.load_docs("test")
    squashed = {d: [re.sub(r"\s+", "", s).lower() for s in ss] for d, ss in docs.items()}
    gold = defaultdict(set)
    for ex in annoctr._links("test", annoctr.ROOT):
        m = annoctr.TECHNIQUE_LINK.search(ex.get("label_link", ""))
        if not m or ex["document"] not in docs:
            continue
        key = re.sub(r"\s+", "", ex.get("context_left", "")[-60:] + ex.get("mention", "")
                     + ex.get("context_right", "")[:60]).lower()
        for i, s in enumerate(squashed[ex["document"]]):
            if key in s:
                gold[ex["document"], i].add(m.group(1))
    return docs, gold


GOLD = {"annoctr": gold_annoctr, "tram": gold_tram, "cti_hal": gold_cti_hal}


class QueryRetriever(Retriever):
    """Retriever that can encode report sentences with a query instruction."""
    query_prompt = None
    _queries = False

    def candidates(self, sentences):
        self._queries = True
        try:
            return super().candidates(sentences)
        finally:
            self._queries = False

    def embed(self, texts):
        if not self.query_prompt:
            return super().embed(texts)
        if self._queries:
            return self.model.encode(texts, prompt=self.query_prompt, normalize_embeddings=True, batch_size=8,
                                     convert_to_numpy=True).astype(np.float32)
        key = lambda t: EmbeddingCache.key(self.model_tag, t)
        missing = [t for t in dict.fromkeys(texts) if key(t) not in self.cache.store]
        if missing:
            vectors = self.model.encode(missing, normalize_embeddings=True, batch_size=8,
                                        convert_to_numpy=True).astype(np.float32)
            self.cache.store.update((key(t), v) for t, v in zip(missing, vectors))
            self.cache.save()
        return np.stack([self.cache.store[key(t)] for t in texts])


def saved_examples(run):
    for name in ("examples.json", "pool.json"):  # earlier runs call it pool.json
        if os.path.exists(f"{run}/{name}"):
            with open(f"{run}/{name}") as f:
                return [(text, tids) for text, tids in json.load(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("encoders", nargs="+")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    base = PipelineConfig()
    kb = load_kb(base)
    for encoder in args.encoders:
        for ds in DATASETS:
            run = f"{args.runs}/{ds}/qwen38/best"
            with open(f"{run}/run_manifest.json") as f:
                manifest = json.load(f)
            docs, gold = GOLD[ds]()
            keys = [(d, i) for d, ss in docs.items() for i in range(len(ss))]
            pairs = [(k, t) for k, v in gold.items() for t in v if t in kb["techniques"]]
            doc_pairs = {(k[0], t) for k, t in pairs}
            if encoder == "traces":
                cands = {(t["doc"], t["sentence_index"]): [c for c, _ in t.get("candidates") or []]
                         for t in traces(f"{run}/traces_test.jsonl")}
            else:
                QueryRetriever.query_prompt = QWEN_QUERY if encoder.startswith("Qwen/Qwen3-Embedding") else None
                r = QueryRetriever(replace(base, embedding_model=encoder, embedding_revision=""), kb, saved_examples(run))
                if fingerprint(r.rows) != manifest["retrieval"]["technique_rows"]:
                    raise SystemExit(f"{ds}: index rows differ from the run's")
                cands = dict(zip(keys, ([t for t, _ in c] for c in r.candidates([docs[d][i] for d, i in keys]))))
            line = []
            for k in KS:
                per_doc = defaultdict(set)
                for (d, _), c in cands.items():
                    per_doc[d].update(c[:k])
                sent = 100 * sum(t in cands.get(key, [])[:k] for key, t in pairs) / len(pairs)
                doc = 100 * sum(t in per_doc[d] for d, t in doc_pairs) / len(doc_pairs)
                line.append(f"R@{k} {sent:.1f}/{doc:.1f}")
            print(f"{encoder} {ds} ({len(pairs)} sentence / {len(doc_pairs)} document pairs): " + "  ".join(line))


if __name__ == "__main__":
    main()
