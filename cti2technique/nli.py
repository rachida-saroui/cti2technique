"""Optional NLI check of a selected technique against its sentence.

Zero-shot classification between "The adversary is using <technique>. <description>."
and a generic alternative; a technique is kept if its hypothesis scores >= threshold.
"""
import re

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
ALTERNATIVE = "This describes a different attack technique"


class NLIJudge:
    def __init__(self, kb, threshold=0.5, device=None):
        import torch
        from transformers import pipeline

        self.kb = kb
        self.threshold = threshold
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self.nli = pipeline("zero-shot-classification", model=NLI_MODEL, device=device)

    def hypothesis(self, tid):
        entry = self.kb["techniques"][tid]
        first_sentence = entry["desc"].split(".")[0].strip()
        return f"The adversary is using {entry['name']}. {first_sentence}."

    def check(self, sentence, tid):
        """Return (accepted, score). The premise is the sentence alone, without context."""
        # sentences that contain the ID itself are accepted
        if re.search(r"\b" + re.escape(tid) + r"(?:\.\d{3})?\b", sentence):
            return True, None
        hypothesis = self.hypothesis(tid)
        result = self.nli(sentence, candidate_labels=[hypothesis, ALTERNATIVE],
                          hypothesis_template="{}", multi_label=False)
        score = result["scores"][result["labels"].index(hypothesis)]
        return score >= self.threshold, score
