"""Turn a report file (PDF, text or Markdown) into sentences."""
import re
import unicodedata

from cti2technique.datasets.common import MIN_WORDS


def pdf_text(path):
    import pymupdf
    with pymupdf.open(path) as doc:
        text = "\n".join(page.get_text() for page in doc)
    return unicodedata.normalize("NFKC", text)


def split_sentences(text):
    """Paragraphs (blank-line separated), then NLTK sentences; units under 5 words are dropped."""
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    out = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        out.extend(s for s in nltk.sent_tokenize(paragraph) if len(s.split()) >= MIN_WORDS)
    return out


def read_report(path):
    if str(path).lower().endswith(".pdf"):
        text = pdf_text(path)
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return split_sentences(text)
