# Emerging low-burden markers vs deployable ATN — analysis & figure code

Reproducibility code for the study:

> **Biological Novelty Is Not Prognostic Value: Emerging Low-Burden Markers Versus Deployable ATN Biomarkers for Predicting Cognitive Decline and Diagnostic Conversion in ADNI and OASIS.**
> Sekine T, et al. (manuscript under review)

This repository contains the **statistical-analysis and figure-generation code** used to produce every reported estimate, table, and figure in the paper. It is released so that reviewers and readers can (a) inspect exactly how each number was derived and (b) re-use the framework to stress-test additional markers against the same ATN benchmark.

## What is (and is not) here

- **Included:** the analysis/figure generators (`src/`). Each script reads a single analysis table (a per-participant CSV) and reproduces the corresponding figure and the printed numeric values (standardized slopes, partial-*r*, two-one-sided-test equivalence verdicts, ΔC-index, and the exploratory upstream matrix).
- **Not included:** participant-level data. The analysis table is built from files downloaded directly from **ADNI** (https://adni.loni.usc.edu) and **OASIS-3** (https://www.oasis-brains.org) under their data use agreements, which **prohibit redistribution**. Qualified investigators obtain these files themselves.

## Upstream imaging pipelines

Imaging markers were extracted with published, fully automated tools (run outside this repository); please cite the original methods:

- **SynthSeg** — atrophy and ventricular volumes
- **SHIVA-PVS** — perivascular spaces
- **DTI-ALPS** — diffusion-tensor analysis along the perivascular space
- automated **choroid-plexus** segmentation, **free-water** imaging, **CSF–BOLD** coupling, **arterial spin labeling (ASL-CBF)**

Fluid markers (plasma GFAP, plasma NfL, CSF α-synuclein SAA) are provided in the ADNI/OASIS tabular downloads.

## Running

```bash
pip install -r requirements.txt
# Point the scripts at your analysis table (built from your ADNI/OASIS downloads):
#   edit the data path near the top of src/_fig_config.py and src/_fig_stats.py
python src/_fig_me_collapse.py        # cognitive-slope collapse (Table 2 / cognition figure)
python src/_fig_conv_collapse.py      # MCI->AD conversion
python src/_fig5_4col.py              # upstream (antecedent) 4-column screen
python src/_fig_atn_benchmark.py      # effect-size scale (Figure 1)
```

> **Paths:** the scripts were genericized from the authors' working tree; local absolute paths were replaced with relative (`./`) paths. Set the input CSV location and output directory to your environment before running. The scripts are provided primarily as a transparent, auditable record of the analysis.

## Statistical approach (summary)

- Primary estimand = the *deployable incremental* effect of each marker after adjusting for age, sex, *APOE* ε4, and available ATN (amyloid PET + tau-PET + MRI atrophy). Analyses are run **within each cohort** (ADNI = discovery, OASIS-3 = external replication); the main analyses do **not** apply ComBat harmonization (reserved for planned cross-cohort validation).
- Equivalence is assessed with **two one-sided tests** against pre-specified SESOI (|partial-*r*| < 0.10 for cognitive slope; ΔC-index 0.02 for conversion). We label markers *equivalent* / *adds* / *inconclusive*.
- The exploratory upstream screen (11 markers × 4 antecedent targets = 44 cells) is controlled by the Benjamini-Hochberg FDR.

## Ethics

Secondary analysis of de-identified ADNI and OASIS-3 data, approved by the Ethics Committee of Nippon Medical School (approval no. M-2025-420).

## License

MIT (see `LICENSE`). If you use this code, please cite the paper above and the ADNI/OASIS-3 data resources.
