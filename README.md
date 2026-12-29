# Molecular-trait label purification unmasks transcript-isoform polarity in GWAS-anchored eQTL–pQTL signals

Reproducible analysis code for:

**Molecular-trait label purification unmasks transcript-isoform polarity in GWAS-anchored eQTL–pQTL signals**  
Guining Zhou (School of Public Health, Anhui Medical University, 81 Meishan Road, Hefei 230032, Anhui, China; E-mail: 19826519923@163.com; ORCID: 0009-0001-8844-9149)

## Overview

This repository audits molecular study labels in Open Targets Platform colocalisation data and quantifies opposite-direction effects between plasma protein quantitative trait loci (pQTLs) and four molecular classes of expression QTLs (eQTLs): pure gene-level expression (`gene_level_ge`), array probe (`eqtl_other`), exon interval (`exon`) and transcript isoform (`tx_isoform`).

Key design features and inference units:

- **GWAS-anchored pairing, not direct eQTL–pQTL colocalisation**: each eQTL and each plasma pQTL was colocalised with the same GWAS lead credible set (`h4 >= 0.8`, `clpp >= 0.3`), and eQTL and pQTL credible sets were then paired on their shared GWAS credible set (`leftLocusId`). Direct eQTL–pQTL colocalisation is not recomputed.
- **Two pQTL projects in the paired dataset**: all 68,340 paired observations come from two plasma pQTL projects—UKB-PPP (`UKB_PPP_EUR`, 175 pQTL studies, 48,155 pairs, 70.46%) and Sun 2018 (`Sun_2018`, 85 pQTL studies, 20,185 pairs, 29.54%)—totalling 260 distinct pQTL studies. No deCODE/Ferkingstad pQTL pairs enter the dataset.
- **Study-level QTL signals**: one vote per `(studyId, leadLocusId)` (n = 4,464 signals; `studyId` and `leadLocusId` are in 1:1 correspondence in this snapshot), spanning 3,901 distinct GWAS lead credible sets (`leftLocusId`). The 68,340 paired observations are reported as a descriptive landscape only because each signal expands across multiple GWAS anchors.
- **Cluster-robust sensitivity models** (`src/sensitivity.py`): binomial GLMs with sandwich cluster-robust variance clustered on `projectId` (42 clusters), `biosampleId` (77 clusters) or `geneId` (249 clusters) accompany unclustered Fisher tests.

## Data sources

All analyses use public, de-identified, summary-level datasets:

| Resource | Use in this study | Public access |
| --- | --- | --- |
| Open Targets Platform (Parquet release: `study`, `credible_set`, `colocalisation`, GRCh38) | Study label audit (`study` table: 3,972,254 studies) and cross-modality colocalised credible sets (`h4 >= 0.8`, `clpp >= 0.3`; lead GWAS-anchored colocalisation `biosample_id` UBERON_0001969 for plasma pQTL matching) | https://platform.opentargets.org/downloads |
| Plasma pQTL resources via Open Targets Platform | UKB-PPP (`UKB_PPP_EUR`, Olink) and Sun 2018 (`Sun_2018`, SomaScan) | Open Targets Platform downloads |
| eQTL Catalogue / GTEx v10 (whole blood, `UBERON_0000178`) | Single-biosample controls, QTL–QTL within-transcriptome reference and FOLR3 locus summary statistics (`QTS000015`, `QTD000356`, `QTD000358`) | https://www.ebi.ac.uk/eqtl/ and https://www.gtexportal.org/ |
| GWAS Catalog REST API v2 (`GCST90727316`) | Verified trait and sample metadata for the FOLR3 colocalisation anchor: serum folate levels (N = 19,380 South Asian discovery; PMID 41896352), not FOLRγ protein | https://www.ebi.ac.uk/gwas/rest/api/v2/studies?accession_id=GCST90727316 |
| Ensembl REST (gene model expansion) | Transcript biotype, canonical status, exon coordinates and protein length | https://rest.ensembl.org/ |

The bundled `data/` directory contains the cross-checked pair table (`matched_pairs.parquet`, 68,340 rows), label-audit summaries, Ensembl gene-model cache, FOLR3 locus inputs and the frozen reference result snapshot (`expected_snapshot.json`), so the full analysis runs offline without re-downloading raw Parquet files.

## Requirements and installation

- Python >= 3.10
- Dependencies listed in `requirements.txt` (exact versions pinned for deterministic cross-platform reproduction of both statistics and figure pixels): `numpy==2.6.0`, `pandas==3.1.2`, `scipy==1.18.1`, `statsmodels==0.15.0`, `duckdb==2.0.1`, `pyarrow==27.0.0`, `matplotlib==3.11.2`, `Pillow==13.0.0`.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the analyses

### 1. Fast path (bundled pair table, ~30–40 seconds)

```bash
python run_all.py
```

Outputs are written to `results/` (`statistics.json`, `verification_report.json`, `run_metadata.json`, `tables/*.csv`) and `figures/` (`Fig1`–`Fig6` and `FigS1`–`FigS2` as 600 dpi LZW TIFF and PNG files). This single command reproduces **all** primary results, all cluster-robust and study-signal sensitivity analyses (Tables S10a–S10c), cross-study polarity purity and dual-polarity enrichment tests (Table S11a–S11d), cross-platform Olink–SomaScan concordance, locus-independence and non-parametric/ICC robustness benchmarks (Table S12a–S12c), main Table 3 (the 9 study-signal-validated genes) and all figures; no separate sensitivity script is required.

### 2. Full end-to-end path from raw Open Targets Parquet (~3–4 minutes)

Download the Parquet datasets for `study`, `credible_set` and `colocalisation` from https://platform.opentargets.org/downloads into a single folder `OT_DIR` with subfolders `OT_DIR/study`, `OT_DIR/credible_set` and `OT_DIR/colocalisation`, then run:

```bash
python run_all.py --ot-dir /path/to/OT_DIR
```

In this mode `run_all.py` executes `sql/01_colocalised_lead_cs_base.sql` and `sql/02_pair_eqtl_pqtl.sql` through DuckDB to rebuild the pair table from scratch, verifies that the rebuilt 68,340 × 17 table matches `data/matched_pairs.parquet` cell-for-cell (`results/pair_extraction_equivalence.json`), and then runs the full statistical, plotting and verification pipeline.

### Command-line options

| Option | Default | Description |
| --- | --- | --- |
| `--ot-dir` | `None` | Optional directory of raw Open Targets Parquet datasets for end-to-end rebuild |
| `--data-dir` | `data/` | Directory containing bundled input tables |
| `--out-dir` | `results/` | Output directory for `statistics.json`, tables and verification reports |
| `--fig-dir` | `figures/` | Output directory for TIFF/PNG figures |
| `--memory-limit` | `3GB` | DuckDB memory cap used during `--ot-dir` extraction |
| `--threads` | `6` | DuckDB worker threads used during `--ot-dir` extraction |
| `--skip-verification` | `False` | Skip snapshot comparison only; all ground-truth assertions still run |

## Upstream data retrieval scripts (optional)

```bash
# Rebuild matched pairs and label-audit CSVs from Open Targets Parquet
python -m src.prepare_data.extract_matched_pairs --ot-dir /path/to/OT_DIR --out-dir data/rebuilt

# Refresh Ensembl transcript/exon/protein annotations from Ensembl REST (cached, incremental)
python -m src.prepare_data.fetch_ensembl_models --out data/ensembl_gene_models.json

# Fetch FOLR3 locus summary statistics (QTD000356, QTD000358) via HTTP Range + tabix index
python -m src.prepare_data.fetch_folr3_data --out-dir data/folr3/rebuilt
```

## Statistical conventions and multiple-testing families

- **Molecular label classification** (`src/ot_mol_class.py`): classifies `eqtl` studies by `traitFromSource` structure into gene-level expression, exon intervals, transcript isoforms (`ENST`) and array-probe phenotypes (`ILMN` prefixes). Classification reproduces all 1,712,542 `eqtl` study labels with zero errors.
- **Comparison direction**: mutually exclusive non-gene-level groups versus pure gene-level expression (`[[opp_group, n_group - opp_group], [opp_ge, n_ge - opp_ge]]`), tested by two-sided Fisher exact tests. All odds ratios are reported with 95% confidence intervals on the Woolf log-odds scale using `scipy.stats.norm.ppf(0.975)`. For 2×2 tables containing a zero cell, `P` is always computed from the uncorrected Fisher exact test, while odds ratios and 95% CIs are reported with Haldane–Anscombe 0.5 continuity correction (`OR_report`, `lo_report`, `hi_report`, `zero_cell_corrected=True`).
- **Anchor-relative sign convention**: `qtl_r` and `pqtl_r` are Open Targets `betaRatioSignAverage` values (±1 in this dataset), and `is_opp = 1` when `qtl_r * pqtl_r < 0` (the QTL effect sign disagrees with the plasma pQTL effect sign relative to the shared GWAS anchor). Multiplication cancels the anchor effect sign, so invariance of `is_opp` across GWAS anchors (4,464 of 4,464 signals pure) is partly a property of the metric; it is not interpreted as independent biological evidence. Cross-entity polarity variation is resolved across molecular entities (34 of 94 ENST-bearing genes contain both purely concordant and purely opposite ENSTs; among the 42 genes with at least 2 ENSTs, 34/42 = 80.95% are dual-polarity, exceeding the label-permutation null expectation of 59.63% with P = 0.00165) and tested against translation-fate annotations. Because `is_opp` is constant within each QTL `studyId`, cross-anchor invariance alone cannot distinguish signal purity from a shared reference frame; we therefore test cross-study purity directly on distinct `studyId` (and `projectId`) units against an exact Poisson-binomial null (`src/cross_study.py`).
- **Multiple-testing families (Benjamini–Hochberg FDR)**: all families are explicitly defined and disjoint across statistical units:
  1. Signal-level comparisons vs pure ge: **m = 4** (non-ge, tx_isoform, exon, eqtl_other each vs pure ge).
  2. ENST-entity translation-fate tests: **m = 3** (non-PC vs PC; non-canonical vs canonical within PC; truncated <80% vs >=80% within PC). BH adjustment is applied separately to Fisher P values (`q_fisher_BH`) and gene-cluster-robust P values (`q_cluster_BH`).
  3. Study-level tx-signal translation-fate sensitivity tests: **m = 3** with the exact same three comparisons as family 2. These 1,031 tx signals derive from the same 162 ENSTs (mean 6.36 signals per ENST) and are reported as sensitivity analyses, not independent replication. Supplementary NMD-specific contrasts are reported separately outside the m = 3 families (in `esm_table_s10c_cluster_translation_fate.csv`).
  4. GTEx whole-blood single-biosample comparisons vs pure ge: **m = 3**.
  5. Cross-study polarity purity tests (exact Poisson-binomial upper tail on pure-entity counts with pool opposite rates estimated empirically per stratum type, plus 20,000-replicate parametric Monte Carlo cross-checks with Phipson–Smyth correction; entities with only one study are structurally pure and excluded from cross-study denominators): **m = 7** pre-specified strata (ENST with `k_study >= 2`, `k_study == 2`, `k_study >= 3` and `k_project >= 2`; exon intervals with `k_study >= 2`, `k_study == 2` and `k_study >= 3`). Two additional cross-biosample context strata (`k_biosample >= 2` for ENST and exon intervals) are descriptive and outside the m = 7 family. Dual-polarity gene enrichment is one single label-permutation test (20,000 permutations of the 64 concordant : 98 opposite pure ENST labels, one-sided Phipson–Smyth P, primary proportion denominator = the 42 genes with >=2 ENSTs, full denominator = all 94 genes also reported). Exported as `esm_table_s11a_cross_study_tests.csv`, `esm_table_s11b_dual_enrichment_summary.csv`, `esm_table_s11c_dual_gene_status_94.csv` and `esm_table_s11d_entity_study_purity_581.csv`.
  6. Per-gene study-signal comparisons (one vote per `(studyId, leadLocusId)`; mutually exclusive non-ge vs pure ge in genes non-empty in both layers): **m = 141** (primary per-gene inferential family). This yields 9 genes with `q_sig < 0.05` (NQO2, RPA2, PRKAB1, M6PR, CTSH, IDUA, LSP1, TIMM10, USP28), all higher in non-ge and also passing pair-level BH q < 0.05. Per-gene pair-level tests (m = 141, 26 significant) are retained as descriptive reference only (`esm_table_s10a_study_signal_gene_tests.csv`, column `q_pair`, and `pair_level_hotspot_top10_internal.csv`).
   - Additional pre-specified validation benchmarks (outside the BH families above; exported as Table S12a–S12c CSVs): (a) cross-platform Olink (UKB_PPP_EUR) versus SomaScan (Sun_2018) directional concordance over the 50 QTL `studyId` units paired to both platforms, tested by one single pre-specified one-sided exact binomial test against a 0.5 agreement baseline (m = 1, with per-class Wilson 95% CIs reported descriptively); (b) locus-independence connected-component counts across shared `leadLocusId` and shared GWAS `leftLocusId` (union graph); (c) non-parametric label-permutation cross-check of cross-study purity (20,000 permutations shuffling all 1,031 study-level ENST `is_opp` labels across fixed per-ENST study slots, seed 20261229, Phipson–Smyth P, cross-checking the parametric Poisson-binomial result without distributional assumptions) and pairwise cross-study directional agreement; (d) beta-binomial intraclass correlation coefficient (ICC rho) estimated as an effect-size model of cross-study directional clustering (with exact boundary limit likelihood at rho = 1 for the all-pure ENST set and profile likelihood-ratio 95% CI; descriptive effect size, not a null test of label exchangeability).
- **Non-parametric tests**: Mann–Whitney U tests are two-sided and accompanied by rank-biserial correlation (`r_rb = 2U/(n1*n2) - 1`) and median difference with fixed-seed bootstrap 95% confidence intervals (`n_boot = 10,000`).
- **Candidate biosample terminology**: `n_biosamples_opp` is the number of biosamples containing at least one reverse pure-ge pair and `n_biosamples_tested` is the number of biosamples with pure-ge measurements for that gene. Among genes with at least 5 reverse pure-ge pairs (`opp_ge >= 5`, 14 genes in total), the 9 genes with `n_biosamples_opp >= 2` form the `cross_biosample` set (main Table 4). The remaining 5 genes have `n_biosamples_opp == 1` and are labelled `single_biosample_reverse_restricted` (reversals restricted to one biosample): NHERF2 (tested in 1 biosample only; 56/56), TBCA (tested in 2; 9/31), CD72 (tested in 2; 8/12), SELL (tested in 5; 5/145) and LSP1 (tested in 15; 40/1,916). Both the summary and the complete per-biosample details for all 14 genes are exported in `esm_all_ge_opp5_candidates.csv` and `esm_table_s9_candidate_biosample_details.csv` (Table S9).

## Reproducibility verification

Every run executes two layers of verification in `src/known_ground_truth.py` and `src/verify_results.py`:

1. **584 consistency and ground-truth assertions** against cross-checked constants (exact sample sizes, 2×2 cell counts, odds ratios `ad/bc`, confidence intervals, Fisher P values, BH q values and family sizes `m`, gene-cluster-robust OR/CIs/P values, study-signal per-gene gene sets, GWAS anchor metadata, exon and intron coordinates, CSV row counts and gene sets), plus a `statsmodels.stats.multitest.multipletests` BH recount on Table S8.
2. **Recursive tolerance diff** (`rtol=1e-12`, `atol=1e-15`) of all **2988** leaf values in `statistics.json` against `data/expected_snapshot.json`, plus a canonical SHA-256 digest over the JSON structure (`6a914a9bf7e416cb869a1008ba064d61d4a2f5ef4dee8ec157237baf51a689c6`).

## Repository layout

```
.
├── data/                          # Bundled input tables, annotations and frozen snapshot
│   ├── matched_pairs.parquet      # 68,340 co-anchored QTL–pQTL pairs (17 columns)
│   ├── expected_snapshot.json     # Frozen reference result dictionary
│   └── folr3/                     # FOLR3 locus colocalisation and structure inputs
├── sql/                           # DuckDB SQL for GWAS-anchored lead credible-set pairing
├── src/
│   ├── ot_mol_class.py            # Molecular label classifier (ge / probe / exon / tx)
│   ├── pairing.py                 # Bundled loader and Open Targets Parquet extractor
│   ├── stats_utils.py             # Wilson CI, Fisher + HA reporting, RR CI, BH, MW effect sizes
│   ├── analysis.py                # Main statistical analyses and table exports
│   ├── sensitivity.py             # Cluster-robust GLMs, study-signal m=141 tests and Table S10 exports
│   ├── cross_study.py             # Cross-study purity, dual-polarity and cross-platform robustness tests (Tables S11–S12)
│   ├── plot_style.py              # Fixed 174 mm figure geometry, fonts and mathtext helpers
│   ├── figures.py                 # Main Fig. 1–6 and supplementary Fig. S1–S2 rendering
│   ├── known_ground_truth.py      # Hard-coded ground-truth and consistency assertions
│   ├── verify_results.py          # Snapshot diff, canonical SHA-256 and verification report
│   └── prepare_data/              # Optional upstream retrieval scripts
├── run_all.py                     # Single entry point (includes sensitivity analyses)
├── requirements.txt
└── LICENSE                        # MIT License
```

## License

Released under the MIT License (see `LICENSE`).
