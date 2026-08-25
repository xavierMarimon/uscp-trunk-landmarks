# uscp-trunk-landmarks

Analysis code and derived data for the manuscript:

> **Toward deep-learning-based markerless estimation of trunk landmarks in children with unilateral spastic cerebral palsy: a cross-sectional agreement study with expert annotation.**
> Domènech-Garcia G, Mengual I, Marimon X, Carrasco-Uribarren A, Portela A, Bagur-Calafat C. *Submitted.*

The study compares a DeepLabCut (ResNet-50) markerless pipeline and semi-automatic tracking (Kinovea 0.9.5) against frame-by-frame expert annotation of five posterior trunk landmarks (C7, right/left scapular base, right/left posterior superior iliac spine) in 84 videos from fourteen children (seven with USCP, seven with neurotypical development), and characterises the spatial organisation of the tracked coordinates with highest-density regions and 95 % covariance confidence ellipses.

Every figure and table of the paper is produced by the scripts in `src/`; no figure was edited manually.

## Repository layout

```
├── src/
│   ├── 01_consolidate_raw_exports.py   raw DLC/Kinovea/expert exports → consolidated CSVs
│   ├── 02_build_group_dataset.py       group-analysis dataset (all 14 participants)
│   ├── 03_main_analysis.py             agreement, spatial organisation, group tests, reliability
│   ├── 04_additional_figures.py        Bland–Altman, per-participant descriptors, supplementary figures
│   └── 05_pipeline_figure.py           Figure 1 (pipeline diagram overlay)
├── assets/
│   ├── body_outline_cm.csv             body-outline polyline (cm) drawn on the spatial figures
│   └── pipeline_diagram_base.png       base raster for Figure 1
├── data/                               input data (see “Data” — mostly not tracked by git)
│   └── participants_public.csv         anonymised participant table (id, group, affected side, MACS)
├── results/
│   ├── tables_final.xlsx               all numerical tables of the published run
│   └── tables_extra.xlsx               Bland–Altman, likelihood and orientation summaries
├── requirements.txt
└── CITATION.cff
```

## Data

The video recordings of the children are **not** distributed: they are identifiable data from a paediatric clinical population and are available from the corresponding authors on reasonable request (ethics approvals FIS-2023-09 and PR-2023-18).

The **derived, de-identified coordinate files** needed to reproduce every figure and table are distributed as a compressed archive attached to the GitHub release of this repository (`uscp-trunk-landmarks-data-v1.0.zip`, ~30 MB). Download it from the *Releases* page and unzip it into `data/`:

| file | content |
|---|---|
| `df_train_v2.csv.gz` | DLC predictions, 72 training videos (12 participants) |
| `df_test_v2.csv.gz` | DLC + Kinovea + expert reference, 12 held-out videos (2 participants) |
| `df_train_full14b.csv.gz` | group-analysis dataset: DLC predictions of all 14 participants (102 782 rows) |
| `groundtruth_v2.csv.gz` | frame-by-frame expert annotation of the held-out videos |
| `labeled_data.csv.gz`, `labeled_data_georgina.csv.gz` | duplicate annotations used for the inter/intra-rater reliability analysis |
| `participants_public.csv` | participant id, group, affected side, MACS level |

All coordinates are metric (cm) after the calibration described in the Methods; participants are identified only by study number.

## Setup

Python ≥ 3.11.

```bash
pip install -r requirements.txt
```

## Reproducing the results

From the repository root (the scripts read the body outline from `assets/`):

```bash
# 0. unpack the release archive into data/ and decompress it: gunzip data/*.gz

# 1. (optional) rebuild the consolidated CSVs from the raw DLC/Kinovea/expert
#    exports — only possible with the raw files, available on request
python src/01_consolidate_raw_exports.py

# 2. build the group-analysis dataset (training pool + held-out DLC rows)
python src/02_build_group_dataset.py --data data

# 3. main analysis: agreement (Figs 3–5, 7–8), spatial organisation and group
#    comparison (Figs 10–11, Tables 1–2), reliability (Fig 9), tables_final.xlsx
python src/03_main_analysis.py --data data --out out --train df_train_full14b.csv --test df_test_v2.csv

# 4. additional figures: Bland–Altman (Fig 6), per-participant descriptors
#    (Fig 12), descriptor correlogram (Fig S1), QQ plots (Fig S2), model
#    confidence (Fig S3), orientation roses (Fig S4)
python src/04_additional_figures.py --tables out/tables_final.xlsx --data data --out out_extra

# 5. Figure 1 (pipeline diagram)
python src/05_pipeline_figure.py --src assets/pipeline_diagram_base.png --out out_extra
```

Notes.

* The model-confidence diagnostics (Fig. S3 and the `likelihood_diagnostics` sheet) are computed from the raw per-frame DLC exports; without the raw files (`--raw`), the pipeline runs and simply skips that table.
* Statistical conventions are those of the paper: Shapiro–Wilk/Anderson–Darling to choose Welch's *t* or Mann–Whitney *U*, Benjamini–Hochberg control of the false discovery rate over the 30 group contrasts, axial statistics on doubled angles with a 10 000-permutation test, and a fixed seed for the KDE subsampling — so reruns are deterministic.
* `results/` contains the output tables of the run reported in the paper, so the numbers can be checked without executing anything.

## Citing

If you use this code or the derived data, please cite the paper (reference above) and this repository — see [`CITATION.cff`](CITATION.cff); GitHub renders it as a "Cite this repository" button.

## License

The code is released under the [MIT License](LICENSE). The derived data are released for research use; the underlying video recordings remain subject to the ethics approvals named above.
