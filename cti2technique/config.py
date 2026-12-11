from dataclasses import dataclass


@dataclass
class PipelineConfig:
    # Retrieval
    embedding_model: str = "basel/ATTACK-BERT"
    embedding_revision: str = "81e30f983a822c606825507b63ae318a6830a8a2"
    device: str = "cuda"
    top_k: int = 20                        # candidate techniques per sentence
    fetch_k: int = 100                     # vectors fetched before grouping them by technique
    min_score: float = 0.10                # cosine floor for a candidate
    score_bonus: bool = True               # +0.01 per extra matching vector of a technique, up to 0.03
    description_sentences: int = 4         # first description sentences indexed separately
    max_examples_per_technique: int = 20   # labeled examples indexed per technique
    retrieval_cache_dir: str = "outputs/retrieval_cache"

    # ATT&CK knowledge base
    enterprise_stix_path: str = "data/enterprise-attack.json"
    mobile_stix_path: str = "data/mobile-attack.json"
    ics_stix_path: str = "data/ics-attack.json"
    include_mobile: bool = False
    include_ics: bool = False
    subtechniques: bool = False            # sub-techniques as techniques of their own (default: parent level)

    # LLM selection
    llm_name: str = "Qwen/Qwen3.8-27B"
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    context_window: int = 4                # sentences shown on each side of the target
    show_scores: bool = True               # print each candidate's retrieval score in the prompt
    few_shot_chars: int | None = 150       # few-shot example text shown (None: whole text)
    confusion_chars: int | None = 200      # confusion lookup example text shown (None: whole text)
    max_tokens: int = 1500
    temperature: float = 0.0
    max_attempts: int = 3                  # retries when the JSON answer is cut off
    max_tokens_cap: int = 8192
    retry_temperature: float = 0.3         # greedy decoding would repeat the same cut-off answer
    request_retries: int = 3               # retries after a connection or server error
    workers: int = 1                       # sentences sent to the LLM concurrently

    # Optional components (all off except the confusion lookup, which is in the best pipeline)
    prompt_rules: bool = True              # cardinality, active-adversary and recon rules in the prompt
    drop_rules: tuple = ()                 # drop single rules: cardinality, active, recon
    checklist: bool = False                # answer present/absent for every candidate instead of picking 0-3
    few_shot_k: int = 0
    few_shot_unlabeled: bool = False       # few-shot examples from all train sentences, labeled or not
    hints_path: str = ""
    confusion_lookup: bool = True
    confusion_examples: int = 2
    confusion_max_techniques: int = 3
    evidence_grounding: bool = False
    nli_judge: bool = False
    nli_threshold: float = 0.5
    nli_device: int | None = None

    output_dir: str = "outputs/run"
