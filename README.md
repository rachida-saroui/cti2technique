# cti2technique

Code and runs for "Mapping Cyber Threat Intelligence to ATT&CK: How Far Can LLMs Go
Without Fine-Tuning?" (ACM SAC 2027).

Extracts MITRE ATT&CK techniques from threat intelligence reports. Each sentence
gets 20 candidate techniques by retrieval, and an LLM picks the ones the sentence
describes. No fine-tuning. Evaluated on AnnoCTR, TRAM2, CTI-HAL and CISA advisories (DSC).

## How it works

```mermaid
flowchart LR
    A["CTI report"] --> B["Sentences, each with 4 sentences<br/>of context on each side"]
    B --> C["Retrieve 20 candidate techniques<br/>(ATTACK-BERT over ATT&CK text<br/>and labeled examples)"]
    C --> D["LLM selects 0 to 3 candidates<br/>(JSON schema: only candidate IDs)"]
    D -- "unsure between 2 or 3" --> E["Second call with labeled<br/>examples of those techniques"]
    D --> F["Union over sentences:<br/>techniques of the report"]
    E --> F
```

Retrieval searches all 216 ATT&CK Enterprise techniques, so any technique can be predicted,
including ones without labeled examples. The LLM is not fine-tuned; labeled examples are only
used for retrieval and for the second call.

## Results

Micro-F1 (%) at document level, parent techniques, open set (any of the 216 Enterprise
techniques may be predicted). Each benchmark uses labeled examples from its own train split;
DSC (73 CISA advisories) uses only examples from the other three datasets.

| Model | AnnoCTR | TRAM2 | CTI-HAL | DSC |
|---|---|---|---|---|
| Qwen3.8-27B (FP8) | 61.7 | 52.4 | 53.1 | 51.3 |
| Gemma 4 31B (QAT, 4-bit) | 60.7 | 50.5 | 50.2 | 52.4 |
| Foundation-Sec-8B-Reasoning | 40.0 | 34.3 | 34.1 | |

On DSC, the released GPT-4o few-shot predictions of TTPFShot reach 37.8 against the same labels.
Precision, recall, macro-F1 and 95% bootstrap intervals are in `paper/results/main.csv` and
`paper/results/dsc.csv`; `paper/README.md` lists the other results and how to recompute them.

## Quickstart

Tested on Linux with Python 3.12, CUDA 13.0 and one NVIDIA A40 (48 GB).

1. Environment, with the exact versions used for the results:

   ```bash
   python3.12 -m venv .venv && . .venv/bin/activate
   pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu130
   pip install -e . --no-deps
   ```

2. Data (ATT&CK is required; the benchmarks are needed for their runs and for the
   labeled examples):

   ```bash
   bash scripts/download_data.sh
   python -m experiments.prepare_cti_hal
   ```

3. Serve a model with vLLM, in another terminal (any OpenAI-compatible server that
   supports JSON-schema output should work; pass its address with `--base-url`):

   ```bash
   vllm serve Qwen/Qwen3.8-27B-FP8 --served-model-name Qwen/Qwen3.8-27B \
       --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85 --enforce-eager
   ```

4. Run the example report:

   ```bash
   python -m experiments.extract examples/sample_report.txt --model Qwen/Qwen3.8-27B
   ```

   Expected output:

   ```
   7 sentences, 11 techniques, 21 s

   T1003  OS Credential Dumping
       - The attackers ran Mimikatz to dump credentials from LSASS memory and used the stolen administrator account to connect to other hosts over Remote Desktop Protocol.

   T1021  Remote Services
       - The attackers ran Mimikatz to dump credentials from LSASS memory and used the stolen administrator account to connect to other hosts over Remote Desktop Protocol.

   T1041  Exfiltration Over C2 Channel
       - Before leaving, they compressed sensitive documents into a password-protected RAR archive and uploaded it to the command and control server over HTTPS.

   T1053  Scheduled Task/Job
       - The loader created a scheduled task so that it would run again every time the user logged on.

   T1055  Process Injection
       - It then injected its payload into a legitimate svchost.exe process to avoid detection.

   T1059  Command and Scripting Interpreter
       - When the victim opened the document and enabled macros, a PowerShell script downloaded a second-stage loader from a remote server.

   T1078  Valid Accounts
       - The attackers ran Mimikatz to dump credentials from LSASS memory and used the stolen administrator account to connect to other hosts over Remote Desktop Protocol.

   T1105  Ingress Tool Transfer
       - When the victim opened the document and enabled macros, a PowerShell script downloaded a second-stage loader from a remote server.

   T1204  User Execution
       - The intrusion began with a spearphishing email that carried a malicious Word document as an attachment.
       - When the victim opened the document and enabled macros, a PowerShell script downloaded a second-stage loader from a remote server.

   T1560  Archive Collected Data
       - Before leaving, they compressed sensitive documents into a password-protected RAR archive and uploaded it to the command and control server over HTTPS.

   T1566  Phishing
       - The intrusion began with a spearphishing email that carried a malicious Word document as an attachment.
   ```

## Models

| Checkpoint | Served as (`--model`) | Weights | vLLM options |
|---|---|---|---|
| `Qwen/Qwen3.8-27B-FP8` | `Qwen/Qwen3.8-27B` | 23 GB | `--max-model-len 16384` |
| `google/gemma-4-31B-it-qat-w4a16-ct` | `google/gemma-4-31B-it` | 23 GB | `--max-model-len 16384 --max-num-batched-tokens 8192` |
| `fdtn-ai/Foundation-Sec-8B-Reasoning` | `fdtn-ai/Foundation-Sec-8B-Reasoning` | 16 GB | `--max-model-len 16384 --reasoning-parser minimax_m2`; run with `--max-tokens 3000 --temperature 0.3` |
| `meta-llama/Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.1-8B-Instruct` | 16 GB | `--max-model-len 16384` (baseline for Foundation-Sec) |

All run on one 48 GB GPU with `--gpu-memory-utilization 0.85 --enforce-eager`. A run also needs
about 22 GB of host memory.

## Your own reports

```bash
python -m experiments.extract my_report.pdf --model Qwen/Qwen3.8-27B --output my_report.json
```

PDF, text and Markdown files are accepted. The output lists each technique with the
sentences that support it; `--output` also saves the LLM's answer for every sentence.
Labeled examples come from AnnoCTR by default (`--examples tram`, `cti_hal` or `none`).
`--subtechniques` reports sub-techniques instead of parent techniques.

## Benchmarks

```bash
python -m experiments.run --dataset annoctr --model Qwen/Qwen3.8-27B --output-dir outputs/annoctr/qwen38/best
```

Each dataset learns only from its own train split: retrieval examples, few-shot examples,
the confusion lookup and hints all come from it. `--examples-from` changes this for the
cross-dataset experiments (`others`, `all`, `own-plus-rare`, or one dataset's name).

Each run writes the scores and timing (`metrics_<split>.json`), the predictions, every
LLM request and answer (`traces_<split>.jsonl`) and a manifest of the code and inputs used.
`python -m experiments.run --help` lists all options.

### Reproducing the paper

All runs reported in the paper are in `runs/`, with the trace of every LLM request and
answer. The scripts in `paper/` recompute the paper's numbers from them without a GPU
(`python -m paper.tables`, `paper.errors`, `paper.sensitivity`, `paper.precision`, ...);
`paper/README.md` lists them and the options of each run to redo it.

### Data sources

| Data | Source | Version |
|---|---|---|
| ATT&CK (Enterprise, Mobile, ICS) | https://github.com/mitre-attack/attack-stix-data | v18.1 |
| AnnoCTR | https://github.com/boschresearch/anno-ctr-lrec-coling-2024 | commit d510b69 |
| TRAM2 (`data/tram2-data/multi_label.json`) | https://github.com/center-for-threat-informed-defense/tram | commit 3deb118 |
| CTI-HAL | https://github.com/dessertlab/CTI-HAL | commit fdab708 |
| DSC (CISA advisories) and TTPFShot's predictions | https://github.com/ait-cti/TTPFShot | commit 91a2b09 |

AnnoCTR uses its official split. TRAM2 uses the split of the SoK paper (Büchel et al.,
USENIX Security 2025); its 31 test titles are in `cti2technique/resources/tram_sok_test.json`.
CTI-HAL has no split: reports are sorted by name and the last 20% are test. DSC is test
only; its examples come from the other datasets (`--examples-from others`). Labeled
examples come only from train splits, and any example that shares text with a test
document is removed. The SoK TRAM2 split has one report twice, in train and in test
(CISA advisory AA22-320A).

`cti2technique/resources/hints/annoctr.json` holds the 63 pair hints used by `--hints`, written
for pairs confused on AnnoCTR train sentences (`annoctr_pairs.json` lists the pairs and
the documents they come from). TRAM2 and CTI-HAL have no hints.

## Files

- `cti2technique/`: dataset loaders, ATT&CK knowledge base, retrieval, LLM selection, scoring
- `experiments/run.py`: runs one benchmark and scores it
- `experiments/extract.py`: extracts techniques from your own report
- `experiments/prepare_cti_hal.py`: converts CTI-HAL PDFs to sentences
- `experiments/analysis/`: analyses of finished runs
- `experiments/sok_baseline.py`: the prompts of Büchel et al. run with our models (needs their code)
- `paper/`: scripts that recompute the paper's numbers and figures from `runs/`
- `runs/`: the runs reported in the paper, with their traces
- `scripts/download_data.sh`: downloads the data
- `examples/`: a sample report
- `requirements.lock`: exact dependency versions
- `tests/`: `pytest`

## Citation

```bibtex
@inproceedings{saroui2027mapping,
  title     = {Mapping Cyber Threat Intelligence to {ATT\&CK}: How Far Can {LLMs} Go Without Fine-Tuning?},
  author    = {Saroui, Rachida and Marchioro, Thomas and Mozharovskyi, Pavlo and Khatoun, Rida and
               Denicou, Pascal and Nguyen, Van-Tam},
  booktitle = {Proceedings of the 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)},
  year      = {2027}
}
```

## License

MIT. The datasets and ATT&CK data have their own licenses.
