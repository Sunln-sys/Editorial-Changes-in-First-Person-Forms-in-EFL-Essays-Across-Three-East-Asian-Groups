# How editing changes first-person frequencies and prompt comparisons in EFL essays

This folder contains the analysis and figure code for manuscript v3. The study compares 240 original–edited essay pairs from 120 writers in the Chinese, Japanese and Korean components of ICNALE. Calibration uses 40 edited documents from eight source essays.

## Inputs and access

Obtain the following files from the [ICNALE project](https://language.sakura.ne.jp/icnale/download.html) under its access conditions.

- ICNALE Edited Essays 3.1 (`ICNALE_EE_3.1.zip`), including individual essays, the information sheet and the calibration files
- ICNALE Participant Background Survey Sheet (`ICNALE_Survey_202603.xlsx`), March 2026, Written Essays records

Keep the inputs outside the repository. The scripts process the corpus locally. On first extraction, enter the archive password when prompted. An existing extraction can also be used by setting the environment variable `ICNALE_EE` to the absolute path of a directory containing one complete copy of the official release. Supply the survey in either case. The runner checks the survey digest and, when extracting, the archive digest against `code/config.json`.

## Reproduce the analyses

Use a fresh Python 3.11 environment. The analysis was run with Python 3.11.11, spaCy 3.7.5 and en_core_web_sm 3.7.1. Run these commands from the directory containing this README, substituting the actual paths to the two inputs.

```sh
python -m pip install -r requirements.txt
python code/run.py --archive "/path/to/ICNALE_EE_3.1.zip" --survey "/path/to/ICNALE_Survey_202603.xlsx"
```

Both file paths default to the corresponding file in the user's Downloads directory. Use `--prepare-only` for input preparation. When using a different release or changing the baseline scripts, start from a clean copy of the repository. Leave Python assertions enabled.

The runner writes local intermediate files under `private/` and aggregate tables under `results/csv/`. Keep the private directory local. It contains participant-level records, copies of inputs and analysis intermediates. Only load intermediates that you generated yourself. Raw essays, identifiers, credentials, fonts and generated outputs are excluded from this distribution.

## Reproduce the figures

For a separate plotting environment, the reference figures used Python 3.12, ReportLab 4.4.9, pypdfium2 5.14.0 and Pillow 13.0.0. Install the plotting dependencies and run the following after the analysis.

```sh
python -m pip install -r requirements-figures.txt
python code/figures_v3.py
```

The script looks for Times New Roman in the Windows Fonts directory. On other systems, set `IJLCR_FONT_DIR` or pass `--font-dir` with a directory containing licensed copies of `times.ttf`, `timesbd.ttf`, `timesi.ttf` and `timesbi.ttf`. Use `--csv-dir` and `--output-dir` to override the default paths. The script creates Figures 1–6 and A1 as PDF, TIFF and PNG under `results/figures/`, together with previews and a ZIP of the vector PDFs and 450 dpi TIFFs. If both dependency sets are available in the analysis environment, `python code/run.py --figures` runs both stages with the default input locations.

## Analysis stages

| Stage | Scripts | Purpose |
| --- | --- | --- |
| Preparation and replication | `code/base.py`, `code/unpack.py`, `code/duplicates.py`, `code/reproduce.py`, `code/upstream/scripts/` | Pair essays, verify metadata, assess duplicates, count forms, fit models and reproduce the baseline alignment |
| Version comparisons | `code/versions.py` | Estimate changes in rates, shares, contrasts and rankings across prompts, groups and proficiency bands |
| Prompt decomposition | `prompt_decomposition.py` | Separate the contributions of token counts and text length in both orders, with paired writer bootstrap intervals |
| Local alignment and calibration | `code/sites.py`, `code/summary.py`, `code/checks.py`, `code/diagnose.py`, `code/extra.py` | Compare token alignments, inspect local contexts and evaluate predictions against Word revision marks |
| Figures | `code/figures_v3.py` | Render v3 figures from aggregate CSV files |

The baseline scripts derive from revision `5ea6b61e3797890fa17be090f8dd1d4b76e0f8d8`. Script 04 uses the existing `freq.LEX` dictionary directly. This incorporates the one-line correction applied in memory during the original supplementary run. The original plotting stage has been superseded by the v3 figures. The statistical settings in the JSON file document the run. Their executable definitions are in the analysis scripts.

## Manuscript crosswalk

Each entry below refers to CSV filenames in `results/csv/`, with the extension omitted. The scripts produce the numerical inputs for the tables. They do not generate the Word manuscript.

| Manuscript item | Source tables |
| --- | --- |
| Table 1 | `forms` |
| Table 2 | `prompt_decomposition` |
| Table 3 | `original_primary_levels`, `original_by_proficiency` (Self_Mentions) |
| Table 4 | `robustness` (pattern_1 through pattern_5) |
| Table 5 | `original_score_associations` |
| Table 6 | `validation` (SM and DP, both sides combined, cutoff 0.58) |
| Table A1 | `original_sensitivity`, `original_exclusion` |
| Table A2 | `context` (BOTH, cutoff 0.58) |
| Table A3 | `calibration_editors`, `trace_by_editor` |
| Figure 1 | `original_by_country_editor` |
| Figure 2 | `original_paradigm`, `version_means` |
| Figure 3 | `version_contrasts` |
| Figure 4 | `original_exclusion` |
| Figure 5 | `cancellation` |
| Figure 6 | `calibration_cells` |
| Figure A1 | `validation` |

## Checks and interpretation

The reference run yielded 1,967 original and 1,988 edited first-person tokens. At least one form count changed in 95 of 240 pairs. The smoking-minus-jobs contrast changed by +1.396 per 1,000 words (pointwise 95% interval 0.331 to 2.539). The proficiency permutation test yielded p = .5802. The bootstrap resamples writers 5,000 times within assignment patterns. The primary permutation test uses 19,999 permutations.

SM denotes SequenceMatcher and DP denotes minimum edit distance. BOTH indicates agreement between the two alignments. Candidate insertions and deletions describe alignments. They cannot independently establish the history of edits.
