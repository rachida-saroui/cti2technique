#!/bin/bash
# Download the datasets and ATT&CK bundles into data/, at the versions used for the results.
# CTI-HAL then needs: python -m experiments.prepare_cti_hal
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/tram2

ATTACK=v18.1
for domain in enterprise mobile ics; do
  curl -fsSL -o "data/$domain-attack.json" \
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/$ATTACK/$domain-attack/$domain-attack.json"
done

clone() {  # clone <url> <dir> <commit>
  [ -d "$2" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
}
clone https://github.com/boschresearch/anno-ctr-lrec-coling-2024.git data/anno-ctr-lrec-coling-2024 d510b6949e1938d47c93a43eedd562dc538439dc
clone https://github.com/dessertlab/CTI-HAL.git data/cti-hal fdab70869761e88995e7bef99b995bff723d68e3

curl -fsSL -o data/tram2/multi_label.json \
  https://raw.githubusercontent.com/center-for-threat-informed-defense/tram/3deb118c338e3cfbd83e60748b9c83c28ff73da3/data/tram2-data/multi_label.json

# DSC (CISA advisories) and TTPFShot's released predictions on them
mkdir -p data/dsc
TTPFSHOT=https://raw.githubusercontent.com/ait-cti/TTPFShot/91a2b094f02f12a7ac9875af521f709bd7240d50
curl -fsSL -o data/dsc/CISA-crawl-rt-ttp-ct.csv "$TTPFSHOT/CISA-crawl-rt-ttp-ct.csv"
curl -fsSL -o data/dsc/ttpfshot_predictions.csv "$TTPFSHOT/df_reports_classification_CISA-77-all-llm-results.csv"

echo "Done. Now run: python -m experiments.prepare_cti_hal"
