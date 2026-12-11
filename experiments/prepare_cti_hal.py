"""Build data/cti_hal.json from a clone of CTI-HAL (https://github.com/dessertlab/CTI-HAL).

    git clone https://github.com/dessertlab/CTI-HAL data/cti-hal
    python -m experiments.prepare_cti_hal

Each report PDF is converted to text with PyMuPDF (NFKC-normalized), split into
paragraphs and then sentences with NLTK; sentences under 5 words are dropped.
Gold is the set of parent technique IDs annotated in the report's JSON file, and the
annotated phrases are kept for building the labeled examples. APT29 was annotated twice;
annotator L is used, as for the other groups there is a single annotator.
"""
import argparse
import glob
import json
import os
import re

from cti2technique.kb import parent_id
from cti2technique.reports import pdf_text, split_sentences


def pdf_by_report(root):
    """{(group, report id): pdf file name}, read from the tables in CTI-HAL's README."""
    with open(os.path.join(root, "README.md")) as f:
        parts = re.split(r"^## (.+?) Reports$", f.read(), flags=re.M)
    mapping = {}
    for group, body in zip(parts[1::2], parts[2::2]):
        for pdf, report in re.findall(r"^\| \[.*?\]\(.*?\) \| (.+?) \| (.+?) \|$", body, flags=re.M):
            mapping[(group.strip().lower(), report.strip().upper())] = pdf.strip()
    return mapping


def annotation_files(root):
    """[(group, report id, path)]; APT29 uses annotator L."""
    files = [(path.split(os.sep)[-2], os.path.splitext(os.path.basename(path))[0], path)
             for path in sorted(glob.glob(os.path.join(root, "data", "*", "*.json")))]
    files += [("apt29", os.path.splitext(os.path.basename(path))[0], path)
              for path in sorted(glob.glob(os.path.join(root, "data", "apt29", "annotator L", "*.json")))]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cti-hal-dir", default="data/cti-hal")
    parser.add_argument("--output", default="data/cti_hal.json")
    args = parser.parse_args()

    pdfs = pdf_by_report(args.cti_hal_dir)
    docs, gold, annotations, skipped = {}, {}, {}, []
    for group, report, path in annotation_files(args.cti_hal_dir):
        name = f"{group}__{report}"
        pdf = pdfs.get((group, report.upper()))
        pdf_path = os.path.join(args.cti_hal_dir, "reports", group, pdf) if pdf else None
        if not pdf_path or not os.path.isfile(pdf_path):
            skipped.append((name, "no PDF"))
            continue
        doc_sentences = split_sentences(pdf_text(pdf_path))
        if not doc_sentences:
            skipped.append((name, "no extractable text"))
            continue
        with open(path) as f:
            entries = [e for e in json.load(f) if e.get("technique")]
        docs[name] = doc_sentences
        gold[name] = sorted({parent_id(e["technique"]) for e in entries})
        annotations[name] = [[e.get("context") or "", parent_id(e["technique"])] for e in entries]

    with open(args.output, "w") as f:
        json.dump({"docs": docs, "gold": gold, "annotations": annotations}, f, indent=1)
    print(f"{len(docs)} reports written to {args.output}")
    for name, reason in skipped:
        print(f"  skipped {name}: {reason}")


if __name__ == "__main__":
    main()
