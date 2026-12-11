# Reproducing the paper

`runs/` holds every run reported in the paper: predictions, scores, the gold and knowledge
base used, the labeled examples, and a trace of every LLM request and answer
(`traces_test.jsonl.gz`). The scripts below recompute all numbers of the paper from them;
no GPU is needed for that.

```bash
python -m paper.tables         # Tables 2-4, ablations, transfer, DSC, sub-techniques, model comparisons
python -m paper.sensitivity    # simple baseline, prompt rules, candidates, retrieval and prompt settings
python -m paper.errors         # Section 6: false-positive categories, false-negative stages
python -m experiments.analysis.sentence_level --run-dir runs/tram/qwen38/best   # Section 6: sentence-level scores
python -m paper.precision      # false positives per report, abstention, Figure (abstention_pr.pdf)
python -m paper.error_review summary    # blinded review of 100 errors (results/error_review/)
python -m paper.sok_baseline   # prompts of Büchel et al. with the same LLM (needs their code, below)
python -m paper.retrieval traces Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Embedding-4B   # Figure 2
python -m experiments.analysis.sok_protocol data/sok/ext_tools/dataset/bosch_test.json runs/annoctr/*/best runs/annoctr/*/sok_space_sub
```

`paper.tables` writes its tables to `paper/results/` as CSV. The data must be downloaded
first (`scripts/download_data.sh`, which also fetches the DSC advisories and TTPFShot's
released predictions).

## Rerunning the LLM

Each directory in `runs/<dataset>/<model>/<name>` was produced by `experiments/run.py`
with the options below, the model served with vLLM as in the main README, and
`--workers 8`. Foundation-Sec also takes `--max-tokens 3000 --temperature 0.3`.

| Name | Options |
|---|---|
| `best` | (none) |
| `ablations/no_confusion` | `--no-confusion-lookup` |
| `ablations/fewshot_unlabeled` | `--few-shot 3 --few-shot-unlabeled` |
| `ablations/nli` | `--nli-judge` |
| `ablations/grounding` | `--evidence-grounding` |
| `ablations/default` | (none; second run of the default configuration) |
| `ablations/no_prompt_rules` | `--no-prompt-rules` |
| `ablations/drop_cardinality`, `drop_active`, `drop_recon` | `--drop-rule cardinality` (`active`, `recon`) |
| `sensitivity/simple_baseline` | `--no-prompt-rules --no-confusion-lookup --max-examples-per-technique 0` |
| `sensitivity/k5`, `k10`, `k30` | `--top-k 5` (`10`, `30`) |
| `sensitivity/hide_scores` | `--hide-scores` |
| `sensitivity/no_score_bonus` | `--no-score-bonus` |
| `sensitivity/examples0`, `examples5` | `--max-examples-per-technique 0` (`5`) |
| `sok_space_sub` (AnnoCTR) | `--subtechniques --technique-list cti2technique/resources/sok_prediction_space.json` |
| `examples_others` | `--examples-from others` |
| `examples_own_plus_rare` | `--examples-from own-plus-rare` |
| `examples_others_sub` (DSC) | `--examples-from others --subtechniques` |
| `best_sub` (TRAM2) | `--subtechniques` |

For example:

```bash
python -m experiments.run --dataset dsc --model google/gemma-4-31B-it --examples-from others \
    --workers 8 --output-dir outputs/dsc/gemma4/examples_others
```

The runs were made during development, so their manifests name commits of the development
repository. Replaying them through this code with the recorded LLM answers gives the same
knowledge base, gold, labeled examples and prompts; the only differences are the order of
candidates with exactly equal retrieval scores, which depends on the hardware computing the
embeddings. LLM answers at temperature 0 are not bit-identical between runs either: two
AnnoCTR, TRAM2 and CTI-HAL reruns of the default configuration differ by 0.3, 0.4 and 0.3
micro-F1 points (`ablations/default` against `best`), and the two DSC runs of Qwen3.8 give the
same micro-F1.

## Prompts of Büchel et al.

`experiments/sok_baseline.py` runs the prompt-based baselines of Büchel et al. (USENIX Security
2025) with our models, using their code for the prompts, answer parsing and scoring. Download
`generation.zip` and `ext_tools.zip` from their artifact (Zenodo, record 15608555) and unzip
both into `data/sok/`:

| File | sha256 |
|---|---|
| `generation.zip` | `c5b1deeaaf345a6343df88d56bfac58c569d847ff43a5d78895b6a523ece766a` |
| `ext_tools.zip` | `51030bc22ebb09e8f24d32c69e71b34af402245caba16d1d75e6a0c1b0d61f0f` |

The runs are in `runs/sok_prompt/` (`rag/` holds the retrieved entries of every sentence). To redo
them, with the model served as in the main README:

```bash
python experiments/sok_baseline.py --embed --out runs/sok_prompt/rag            # needs a GPU, before vLLM
python experiments/sok_baseline.py --generate --score --model Qwen/Qwen3.8-27B --base-url http://localhost:8000/v1 \
    --rag-dir runs/sok_prompt/rag --out runs/sok_prompt/qwen38
python experiments/sok_baseline.py --generate --score --open-set --methods rag rag_fsp --model Qwen/Qwen3.8-27B \
    --base-url http://localhost:8000/v1 --rag-dir runs/sok_prompt/rag --out runs/sok_prompt/qwen38_open
```

`llama31` is the same with `meta-llama/Llama-3.1-8B-Instruct`; it checks the harness against their
Table 9. Their RAG entry embeddings could not be reproduced from the released code, so the entries
are embedded again here; the RAG prompts are therefore an adaptation, and score 8 to 9 points
below their published RAG results with Llama-3.1-8B, while the direct and few-shot prompts are
within 3 points.

## Blinded error review

`results/error_review/` holds the 100 sampled errors (`items.jsonl`, as shown to the judges), which
error each item is (`key.jsonl`), the instructions, and the labels of the two judges, both LLMs
(`judge_a.jsonl`: Claude Opus 5.5, `judge_b.jsonl`: Claude Sonnet 5.5). `python -m paper.error_review
sample` recreates the sample from `runs/`.
