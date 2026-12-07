# Robustness Boundaries of Sleep Spindle Detection Benchmarks

Reproduction package for the manuscript *"Robustness Boundaries of Sleep Spindle Detection Benchmarks: Cross-Generation Evidence from Human Annotation, Deployment Cascade, and a Validated Controlled Reference"* (submission to IEEE JBHI).

This repository releases **all code, parameters and verification records** used in the study, as stated in the paper's Data Availability section.

## What is here

| Directory | Contents |
|---|---|
| `code/` | All analysis scripts: dataset audit, DREAMS cascade experiment, controlled-reference generator (`build_sim_edf.py`, physiological version `build_sim_edf_physio.py`, real-slice variant `build_real_slice_edf.py`), dose-gradient experiments (`sim_sw_dense_gradient.py`, multiseg / realref / sleep-edf variants), matching and metric computation, external validation on NAP, statistical tests (Holm, bootstrap, permutation, Spearman). |
| `code/run_official_spindler.m`, `code/compare_spindler_matlab.py` | Official Spindler (v2) MATLAB pipeline used verbatim; per-atom verification showed 100/100 atoms identical to the vendor reference. |
| `results_tables/` | Every per-excerpt, per-condition table quoted in the paper (pooled main table, expert agreement, cascade, dose gradient, crossing points, background-only false positives, MODA/SS2 overlap, NAP external validation). |
| `figs_en/` | Final English figures (PNG/PDF). Current submission figure numbering follows the manuscript; some files with earlier numbering are kept as intermediate versions. |
| `paper/` | Markdown source of the English manuscript (sections 01-06 + merged 07), `figures_src/` contains the DOCX/PDF builder and English figure scripts. |
| `verification_records/` | The full-text numerical audit checklists (three rounds, incl. external review responses). |

## Pipelines compared

- **YASA** (staged-tool baseline), **Spindler** (2nd generation, official MATLAB, default parameters, per-excerpt oracle selection as noted in the paper), **SUMO** (Slim U-Net, MIT-licensed upstream by Kaulen et al. 2022, used zero-shot), **OpenSpindleNet** (3rd generation, used zero-shot).
- SUMO upstream: https://github.com/JuliaSchneider/sumo (MIT). Pretrained weights are obtained from the upstream repositories; they are **not** redistributed here.

## Data

No raw EEG is included (third-party data licenses).

- **DREAMS**: https://pdfs.semanticscholar.org / PhysioNet DREAMS challenge archive.
- **NAP nap archive** (Ellmore & Mei): OSF `chav7`.
- **Sleep-EDF**: PhysioNet (used for the independent-library replication of the slow-wave mechanism).
- **MASS-SS2**: via Borealis data use agreement; `code/fetch_mass_borealis.py` documents the request flow (requires your own approved token, never committed).

## Reproducing the headline numbers

1. Place DREAMS excerpts under a local data directory (paths are configured at the top of each script; the working-tree convention is `论文一_工作区/01_数据集/`).
2. `python code/audit_data.py` — dataset integrity check quoted in Sec. II.
3. Main table: detection caches per pipeline, then `python code/build_main_table.py` → `主表_四算法两口径.csv`.
4. Controlled arm: `build_sim_edf.py` (initial), `build_sim_edf_physio.py` (physiological), gradients via `sim_sw_*_gradient*.py`.
5. Statistics: `STAT_两两比较` produced by the comparison script; Spearman crossing analysis in `code/_analyze_multiseg.py`.

Every number printed in the manuscript can be traced to a CSV in `results_tables/`; the audit checklists in `verification_records/` record where each was cross-checked.

## Environment

Python 3.13 with numpy / pandas / scipy / matplotlib / tensorflow (OSPN) / torch (SUMO). Deep pipelines run with their upstream default preprocessing, unmodified (this is a stated protocol choice, see Sec. II).

## License of our code

MIT (third-party detectors remain under their own licenses; see above).
