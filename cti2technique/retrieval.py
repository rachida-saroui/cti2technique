"""Dense retrieval of candidate techniques and labeled examples.

A technique is indexed by its name, its description, the first description sentences
and up to max_examples_per_technique train examples. Its score is the best cosine
over these vectors, plus a small bonus when several of them match.
"""
import hashlib
import os
import pickle
import re
import tempfile
from collections import defaultdict

import faiss
import numpy as np

from cti2technique.artifacts import fingerprint
from cti2technique.datasets.common import normalize


class EmbeddingCache:
    """Sentence embeddings on disk, keyed by model and text."""

    def __init__(self, path):
        self.path = path
        self.store = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.store = pickle.load(f)

    @staticmethod
    def key(model_tag, text):
        return hashlib.sha256(f"{model_tag}\x00{text}".encode()).hexdigest()

    def save(self):
        # write to a temp file so a concurrent reader never sees a partial pickle
        directory = os.path.dirname(self.path) or "."
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".emb_cache.")
        with os.fdopen(fd, "wb") as f:
            pickle.dump(self.store, f)
        os.replace(tmp, self.path)


class Retriever:
    def __init__(self, cfg, kb, examples, with_examples=False, shots=None):
        from sentence_transformers import SentenceTransformer
        import torch

        self.cfg = cfg
        self.kb = kb
        device = cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(cfg.embedding_model, revision=cfg.embedding_revision or None,
                                         device=device)
        self.model_tag = cfg.embedding_model.replace("/", "_") + "_" + (cfg.embedding_revision or "main")[:12]
        os.makedirs(cfg.retrieval_cache_dir, exist_ok=True)
        self.cache = EmbeddingCache(os.path.join(cfg.retrieval_cache_dir, f"embeddings_{self.model_tag}.pkl"))

        self.rows = self._technique_rows(examples)
        self.index = self._load_or_build_index(self.rows)
        self.identity = {"embedding_model": cfg.embedding_model, "embedding_revision": cfg.embedding_revision,
                         "technique_rows": fingerprint(self.rows)}

        self.examples = list(examples) if with_examples else []
        self.example_vectors = self.embed([t for t, _ in self.examples]) if self.examples else None
        self.examples_by_tid = defaultdict(list)
        for i, (_, tids) in enumerate(self.examples):
            for tid in tids:
                self.examples_by_tid[tid].append(i)
        if with_examples:
            self.identity["examples"] = fingerprint(self.examples)

        # few-shot pool: the labeled examples, or all train sentences with --few-shot-unlabeled
        self.shots = list(shots) if shots is not None else None
        self.shot_vectors = self.embed([t for t, _ in self.shots]) if self.shots else None
        if self.shots is not None:
            self.identity["few_shot_sentences"] = fingerprint(self.shots)

    def embed(self, texts):
        missing = [t for t in dict.fromkeys(texts) if EmbeddingCache.key(self.model_tag, t) not in self.cache.store]
        if missing:
            vectors = self.model.encode(missing, normalize_embeddings=True, batch_size=64,
                                        show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            for text, v in zip(missing, vectors):
                self.cache.store[EmbeddingCache.key(self.model_tag, text)] = v
            self.cache.save()
        return np.stack([self.cache.store[EmbeddingCache.key(self.model_tag, t)] for t in texts])

    def _technique_rows(self, examples):
        per_tid = defaultdict(list)
        for text, tids in examples:
            for tid in tids:
                if tid in self.kb["techniques"] and len(per_tid[tid]) < self.cfg.max_examples_per_technique:
                    per_tid[tid].append(text)
        rows = []
        for tid, entry in self.kb["techniques"].items():
            name, desc = entry["name"], entry["desc"]
            if name:
                rows.append((tid, name))
            if desc:
                rows.append((tid, f"{name}: {desc}"))
                for sentence in re.split(r"(?<=[.!?])\s+", desc)[: self.cfg.description_sentences]:
                    if len(sentence.split()) >= 5:
                        rows.append((tid, f"{name}: {sentence.strip()}"))
            rows.extend((tid, text) for text in per_tid[tid])
        return rows

    def _load_or_build_index(self, rows):
        path = os.path.join(self.cfg.retrieval_cache_dir,
                            f"techniques_{self.model_tag}_{fingerprint(rows)[:16]}.faiss")
        if os.path.exists(path):
            return faiss.read_index(path)
        vectors = self.embed([text for _, text in rows])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        tmp = f"{path}.{os.getpid()}.tmp"
        faiss.write_index(index, tmp)
        os.replace(tmp, path)
        return index

    def candidates(self, sentences):
        """For each sentence, up to top_k (technique ID, score) pairs, best first."""
        if not sentences:
            return []
        fetch_k = min(max(self.cfg.top_k, self.cfg.fetch_k), self.index.ntotal)
        scores, idxs = self.index.search(self.embed(sentences), fetch_k)
        out = []
        for row_scores, row_idxs in zip(scores, idxs):
            best, hits = {}, defaultdict(int)
            for score, i in zip(row_scores, row_idxs):
                if i < 0 or score < self.cfg.min_score:
                    continue
                tid = self.rows[i][0]
                hits[tid] += 1
                best[tid] = max(best.get(tid, float(score)), float(score))
            bonus = {tid: min(0.03, 0.01 * (n - 1)) if self.cfg.score_bonus else 0.0 for tid, n in hits.items()}
            scored = [(tid, s + bonus[tid]) for tid, s in best.items()]
            scored.sort(key=lambda x: -x[1])
            out.append(scored[: self.cfg.top_k])
        return out

    def _labeled(self, i):
        text, tids = self.examples[i]
        return text, [f"{t} ({self.kb['techniques'][t]['name']})" for t in tids if t in self.kb["techniques"]]

    def _shot(self, i):
        # IDs outside the KB are kept so that "none" only means no label
        text, tids = self.shots[i]
        return text, [f"{t} ({self.kb['techniques'][t]['name']})" if t in self.kb["techniques"] else t
                      for t in tids]

    def nearest_examples(self, sentences, k):
        """For each sentence, the k most similar examples, never the sentence itself."""
        examples, vectors, label = self.examples, self.example_vectors, self._labeled
        if self.shots is not None:
            examples, vectors, label = self.shots, self.shot_vectors, self._shot
        if not examples or not sentences:
            return [[] for _ in sentences]
        sims = self.embed(sentences) @ vectors.T
        out = []
        for sentence, row in zip(sentences, sims):
            query = normalize(sentence)
            picked = []
            for i in np.argsort(-row):
                if normalize(examples[i][0]) != query:
                    picked.append(label(i))
                if len(picked) == k:
                    break
            out.append(picked)
        return out

    def examples_for(self, sentence, tids, per_tid):
        """For each technique, the per_tid labeled examples closest to the sentence."""
        query = normalize(sentence)
        q = self.embed([sentence])[0]
        out = {}
        for tid in tids:
            ids = [i for i in self.examples_by_tid.get(tid, []) if normalize(self.examples[i][0]) != query]
            order = np.argsort(-(self.example_vectors[ids] @ q))[:per_tid] if ids else []
            out[tid] = [self._labeled(ids[j]) for j in order]
        return out
