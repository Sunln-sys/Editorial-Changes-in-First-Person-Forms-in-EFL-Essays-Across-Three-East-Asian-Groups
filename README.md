# How editing changes first-person frequencies and prompt comparisons in EFL essays

The `scripts` directory contains the original analysis scripts.

The `IJLCR_v3_code` directory contains the complete analysis
pipeline for the revised manuscript, including supplementary
analyses, robustness checks, prompt-specific decomposition,
and figure generation.

Python analysis scripts for 240 original and edited essay pairs from 120 writers in ICNALE Edited Essays 3.1. The analysis tracks changes in counts of ten first-person forms. These are surface forms, not validated discourse-function labels.

## Setup

Use Python 3.11 in a virtual environment. From the repository root, run:

    python -m pip install -r requirements.txt

Registered researchers can obtain the corpus from https://language.sakura.ne.jp/icnale/download.html under the project's terms. This repository contains code only. It does not include essays, participant records, revision files or credentials.

Extract ICNALE Edited Essays 3.1 under data/ee/ and preserve the original folder structure, including the unmerged files, the Excel infosheet and the calibration documents. Place the participant survey at data/ICNALE_Survey_202603.xlsx. Alternatively set ICNALE_EE to the extracted directory for all stages and pass --survey PATH to stage 01.

## Workflow

Run the scripts in order from the repository root.

    python scripts/01_data_preprocessing.py
    python scripts/02_frequency_analysis.py
    python scripts/03_statistical_analysis.py
    python scripts/04_token_alignment.py
    python scripts/05_visualization.py

1. Validate original and edited versions, match survey records, recover the stratified pilot sample and identify overlapping calibration writers.
2. Count lexical forms and distinguish changes in composition, total counts and rates per 1,000 words.
3. Run writer-level permutation tests, bootstrap intervals, regression models, robustness checks and simulations.
4. Align sentences and tokens, compare predictions with Word revision traces and summarize grammatical contexts.
5. Draw four English figures in PNG, TIFF and PDF formats.

## Outputs

Local intermediate records in work/ may contain identifiers and must remain private. Aggregate results are written under results/ and reports/extension/. Figures are saved in results/extension/figures/. The supplied .gitignore excludes inputs and generated files.

## Interpretation

The analysis is exploratory. The main comparison conditions on observed editor assignment patterns. Editor and regional group are partly confounded. The eight calibration sources overlap with the main sample and do not increase its size. Revision traces provide a check on alignment, not a semantic gold standard.

## Corpus reference

Ishikawa, S. (2023). The ICNALE guide: An introduction to a learner corpus study on Asian learners' L2 English. Routledge. https://doi.org/10.4324/9781003252528
