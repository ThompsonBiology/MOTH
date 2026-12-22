# MOTH (Multi-Omics Testing of Hypotheses)

**MOTH** (`moth-omics`, `v1.0.0`) is an open-source, no-code local Python workbench for testing explicit biological hypotheses across **transcriptomics**, **spatial mass spectrometry imaging (MALDI/DESI-MSI)**, and **LC-MS / GC-MS metabolomics**. It runs locally in a web browser, scores predictions symmetrically against chance, exports `600 DPI PNG` and `SVG` dot plots, and produces standalone Python reproducibility bundles.

- **Paper:** *Frontiers in Bioinformatics* (*Research Topic: EasyOmics*, Technology and Code)
- **License:** MIT (see `LICENSE`)
- **Verify this release:** `python scripts/verify_release.py --no-docker`

---

## Quickstart

Requires **Python >= 3.11** (Linux, macOS, or Windows). On Apple silicon, `pip` installation requires macOS 12 or later; older macOS systems can use `conda-forge` or Docker.

### Install

```bash
# Option 1: pip
pip install -r requirements.txt
pip install -e .

# Option 2: conda-forge
conda env create -f environment.yml
conda activate moth
pip install -e .

# Option 3: Docker
docker compose up --build
```

### Launch

```bash
moth-ui                       # or: streamlit run moth_omics/app.py
```

On macOS Finder, you can also double-click `Launch_MOTH.command`. Click **Load Built-in Demo Dataset** in the sidebar to explore all six tabs immediately with a synthetic multi-omics dataset (no external files required).

---

## Six-Tab Workflow

1. **Start & Hypothesis (Tab 1):** Define a primary hypothesis (`H1`), competing explanation (`H2`), and negative controls (`H0`), run pre-analysis power, discriminability, and two one-sided equivalence (`TOST`) checks, compute exact-mass adduct `m/z` values, and view symmetric Benjamini–Hochberg verdicts (*Supported*, *Refuted*, or *Inconclusive*).
2. **Transcriptomics (Tab 2):** Analyze bulk RNA-seq counts/TPM/FPKM, pre-computed DESeq2/edgeR/limma tables, or large `.h5ad` single-cell atlases by reading only selected genes directly from compressed disk storage. Includes cell-type filtering, donor-level pseudobulk testing, two-factor linear models, correlation-aware pathway testing, `GSEApy` enrichment, and `600 DPI PNG` / `SVG` dot plots.
3. **Spatial MALDI-MSI (Tab 3):** Load single- or dual-polarity `.imzML`/`.ibd` runs (cached on disk for rapid threshold adjustments) or search and import public `METASPACE` datasets. Enter custom target, reference, and exclusion `m/z` ions, test `Raw`, `TIC`, `RMS`, and `Median` scaling, adjust bivariate gating sliders, and run Moran's *I* spatial block-permutation tests.
4. **GC-MS / LC-MS Metabolomics (Tab 4):** Import CSV, TSV, or Excel peak tables (`samples_as_rows` or vendor `features_as_rows`) or connect live to NIH Metabolomics Workbench with verified local backup snapshots. Screens `MS2` match quality, mass accuracy (`<= 5 ppm`), human-database bias, synthetic pharmaceutical names, and lab contaminants (`plant`, `mammalian`, `microbe`, or `general` context), with optional `Wikidata`/`LOTUS` formula lookup, PCA, heatmaps, volcano plots, ANOVA, two-factor models, and `600 DPI PNG` / `SVG` dot plots.
5. **Cross-Modal Compare (Tab 5):** Compute paired sample-level gene–metabolite correlations (Spearman/Pearson) or unpaired pathway-direction concordance across separate RNA and metabolomics cohorts, with `600 DPI PNG` / `SVG` dot plots.
6. **Reproducibility Export (Tab 6):** Export a self-contained ZIP containing the Hypothesis Card manifest, bundled inputs/snapshot, figures, result tables, and a standalone `reproduce_analysis.py` script.

---

## Testing and Local Verification

```bash
# Run the full test suite
pytest -q
```

Expected: **185 passed** online on any fresh installation (or **183 passed, 2 skipped** offline when the NIH Metabolomics Workbench service is unreachable). All other tests are self-contained and require no external raw data files.

```bash
# Verify environment, dependencies, tests, app startup, and MANIFEST.sha256
python scripts/verify_release.py --no-docker

# Verify the bundled ST004767 backup snapshot
python -m moth_omics.cli --check-dataset ST004767
```

`scripts/verify_release.py` writes a local `VERIFICATION_REPORT.md` (ignored by git) and checks all `50` files recorded in `MANIFEST.sha256`.

---

## Reproducing the Case Studies

```bash
python scripts/run_case_study_2a_lactuca.py    # downloads GSE241604 from GEO on first run
python scripts/run_case_study_2b_guayule.py    # downloads supplementary data on first run
python scripts/run_case_study_1_pdac.py        # requires local raw files listed below
```

Case Study 1 requires third-party raw files placed in `data/` (or set `MOTH_PDAC_DATA_DIR`):

| File | Source |
| :--- | :--- |
| `GSE202051_processed.h5ad` | NCBI GEO `GSE202051` (~37 GB) |
| `Werba2023_processed_stitched.h5ad` | NCBI GEO `GSE205013` |
| `elife-44235-fig2-data1-v2.xlsx` (and `fig5`/`fig6`) | Sullivan et al. (2019), *eLife* 8, e44235 |
| `Cohort_Pathogenesis_Stats.csv` and `T2`–`T11` `.imzML`/`.ibd` | Wu et al. (2025), *iScience* 28(6), 112681 |

---

## Citation

```bibtex
@article{thompson2026moth,
  title   = {MOTH: Multi-Omics Testing of Hypotheses --- A No-Code, Glass-Box Platform for Reproducible Cross-Modal Transcriptomics and Metabolomics},
  author  = {Thompson, Derek L. and Ocampo, Emilio A. and Ray, William C.},
  journal = {Frontiers in Bioinformatics},
  year    = {2026},
  note    = {Technology and Code, Research Topic: EasyOmics}
}
```
