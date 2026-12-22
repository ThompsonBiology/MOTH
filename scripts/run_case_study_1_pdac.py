"""Case Study 1 Runner: Expanded PDAC Audit (GSE202051 H1+H2, Werba2023, Sullivan TIF, ST004767 Plasma, Wu MALDI-MSI)."""

from __future__ import annotations

from dataclasses import asdict
import json
import sys

try:  # Unix only; absent on Windows, where peak RSS is reported as unavailable
    import resource
except ImportError:
    resource = None
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy import sparse, stats

from moth_omics.paths import get_cache_dir, get_data_dir, get_pdac_raw_dir, get_repo_root
from moth_omics.core.chemistry import ppm_to_da
from moth_omics.core.codegen import build_reproducibility_bundle, generate_manifest_json
from moth_omics.core.design import card_fingerprint
from moth_omics.core.hypothesis import EvidenceItem, HypothesisCard, get_preset_cards, score_against_card, summarize_scorecard
from moth_omics.core.spatial_msi import (
    DEFAULT_PDAC_PARAMS,
    SpatialIonCube,
    load_imzml_cube,
    plot_cohort_paired_comparison,
    plot_pdac_5panel,
    run_cohort_spatial_stats,
    run_pdac_h2_spatial_audit,
    run_pdac_spatial_slice,
    run_threshold_sensitivity_sweep,
)
from moth_omics.core.tabular_omics import (
    fetch_metabolomics_workbench_analysis,
    load_sullivan_tif_excels,
    plot_tif_vs_plasma,
    run_differential_metabolites,
)
from moth_omics.core.transcriptomics import (
    load_h5ad_sliced,
    plot_multiomic_dotplot,
    plot_umap,
    run_pseudobulk_de,
)


def _cluster_means(adata: sc.AnnData, genes: List[str], cluster_col: str = "leiden") -> pd.DataFrame:
    valid = [g for g in genes if g in adata.var_names]
    sub = adata[:, valid].X
    arr = sub.toarray() if sparse.issparse(sub) else np.asarray(sub)
    df = pd.DataFrame(arr, columns=valid, index=adata.obs_names)
    df[cluster_col] = adata.obs[cluster_col].astype(str).values
    return df.groupby(cluster_col, observed=True).mean()


def _extract_pseudobulk_matrix(adata: sc.AnnData, genes: List[str], compartment: str) -> pd.DataFrame:
    sub = adata[adata.obs["broad_celltypes"].astype(str) == compartment]
    valid = [g for g in genes if g in sub.var_names]
    X = sub[:, valid].X
    arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
    df = pd.DataFrame(arr, columns=valid, index=sub.obs_names)
    df["pid"] = sub.obs["pid"].astype(str).values
    return df.groupby("pid").mean()


def main() -> None:
    root = get_repo_root()
    data_dir = get_pdac_raw_dir()
    arch_candidates = [
        data_dir,
        get_data_dir() / "cs1_pdac",
        root.parent / "archive" / "Files and Programs",
    ]
    arch_dir = next(
        (cand for cand in arch_candidates if (cand / "elife-44235-fig5-data1-v2.xlsx").exists()),
        data_dir,
    )
    out_dir = root / "results" / "cs1_pdac"
    bench_dir = root / "results" / "benchmarks"
    cache_dir = get_cache_dir(create=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    card = get_preset_cards()["CS1_PDAC"]

    # ==================================================================
    # 1. MODULE 1: Out-of-Core GSE202051 (H1 + H2 Randle) + Werba2023
    # ==================================================================
    pdac_genes = [
        "PDK1", "PDK2", "PDK3", "PDK4", "SLC16A3", "SLC2A1", "LDHA",
        "ULK1", "SIRT1", "TXNIP", "ATG5", "BAX", "CASP3", "CASP9",
        "DDIT3", "ATF4", "BAK1", "PPP1R15A", "DNAJB9", "PDIA4", "SOD2",
        "PECAM1", "VWF", "FAS", "CD274", "CXCL10", "INS", "GCG", "CHGA",
    ]
    # Check the Module 1 and 3 inputs before
    # touching them. Without this the script dies on a bare FileNotFoundError
    # from `.stat()`, which says what is missing but not where it should go or
    # where it comes from. The spatial section already reports its missing
    # files clearly; this makes the earlier sections behave the same way.
    _required_now = {
        "GSE202051_processed.h5ad": "Module 1 transcriptomics (GEO: GSE202051)",
        "Werba2023_processed_stitched.h5ad": "Module 1 H2 arm (Werba et al. 2023)",
        "Cohort_Pathogenesis_Stats.csv": "legacy cohort comparison",
    }
    _absent = {n: w for n, w in _required_now.items() if not (data_dir / n).exists()}
    if _absent:
        print("\n" + "=" * 72)
        print("Case Study 1 cannot start: required input files are not present.")
        print("=" * 72)
        print(f"Looking in: {data_dir}")
        for _name, _what in _absent.items():
            print(f"  missing  {_name}")
            print(f"           {_what}")
        print()
        print("These are not distributed with the package because of their size.")
        print("Place them in the directory above, or point MOTH_PDAC_DATA_DIR at")
        print("the folder that holds them, then run this script again.")
        print("Case Studies 2A and 2B have no such dependency and run as they are.")
        print("=" * 72 + "\n")
        return

    gse_path = data_dir / "GSE202051_processed.h5ad"
    gse_disk_gb = gse_path.stat().st_size / (1024 ** 3)
    adata_gse, gse_slice_stats = load_h5ad_sliced(
        gse_path,
        target_genes=pdac_genes,
        obs_filter_col="broad_celltypes",
        exclude_values=["unknown"],
        prefer_raw=True,
    )
    _ru_scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    gse_peak_rss_mb = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / _ru_scale
        if resource is not None else float("nan")
    )
    adata_gse.obs["treatment_binary"] = (
        adata_gse.obs["treatment_status"]
        .astype(str)
        .apply(lambda x: "Untreated" if x == "Untreated" else "Treated")
    )

    pb_frames: List[pd.DataFrame] = []
    for comp in ("Endocrine", "Epithelial", "Endothelial", "Immune"):
        genes_sub = (
            ["PECAM1", "VWF", "PDK1", "PDK2", "PDK3", "PDK4"]
            if comp == "Endothelial"
            else (["FAS", "CD274", "CXCL10", "PDK4"] if comp == "Immune" else pdac_genes)
        )
        de_df, _ = run_pseudobulk_de(
            adata_gse,
            genes=genes_sub,
            group_col="treatment_binary",
            group_a="Treated",
            group_b="Untreated",
            sample_col="pid",
            subset_col="broad_celltypes",
            subset_val=comp,
            min_cells_per_sample=10,
            is_log1p=True,
        )
        de_df["comparison"] = "Treated_vs_Untreated"
        pb_frames.append(de_df)

    for comp in ("Endocrine", "Epithelial"):
        de_crtl, _ = run_pseudobulk_de(
            adata_gse,
            genes=pdac_genes,
            group_col="new_treatment",
            group_a="CRTl",
            group_b="Untreated",
            sample_col="pid",
            subset_col="broad_celltypes",
            subset_val=comp,
            min_cells_per_sample=5,
            is_log1p=True,
        )
        de_crtl["comparison"] = "CRTl_vs_Untreated"
        pb_frames.append(de_crtl)

    gse_pb_df = pd.concat(pb_frames, ignore_index=True)
    gse_pb_df.to_csv(out_dir / "cs1_gse202051_pseudobulk_de.csv", index=False)

    # H2 Randle-Cycle Lipid/Hypoxia Extension on GSE202051
    h2_randle_genes = [
        "PDK4", "PDK1", "PDK3", "SLC2A1", "SLC16A3", "LDHA",
        "PPARA", "PPARG", "CD36", "CPT1A", "FABP4", "FABP5", "PLIN2", "ACSL4",
        "HIF1A", "VEGFA", "CERS2", "CERS5", "CERS6",
        "TXNIP", "DDIT3", "ATF4", "XBP1", "HSPA5", "BAX", "CASP3", "ATG5",
    ]
    adata_h2, _ = load_h5ad_sliced(
        gse_path,
        target_genes=h2_randle_genes,
        obs_filter_col="broad_celltypes",
        exclude_values=["unknown"],
        prefer_raw=True,
    )
    adata_h2.obs["treatment_binary"] = (
        adata_h2.obs["treatment_status"]
        .astype(str)
        .apply(lambda x: "Untreated" if x == "Untreated" else "Treated")
    )
    h2_epi_de, _ = run_pseudobulk_de(
        adata_h2,
        genes=h2_randle_genes,
        group_col="treatment_binary",
        group_a="Treated",
        group_b="Untreated",
        sample_col="pid",
        subset_col="broad_celltypes",
        subset_val="Epithelial",
        min_cells_per_sample=10,
        is_log1p=True,
    )
    h2_epi_de.to_csv(out_dir / "cs1_gse202051_h2_randle_de.csv", index=False)

    epi_pb = _extract_pseudobulk_matrix(adata_h2, h2_randle_genes, "Epithelial")
    endo_pb = _extract_pseudobulk_matrix(adata_h2, h2_randle_genes, "Endocrine")
    epi_trt_map = (
        adata_h2.obs[adata_h2.obs["broad_celltypes"].astype(str) == "Epithelial"]
        .groupby("pid")["treatment_binary"]
        .first()
        .to_dict()
    )

    corr_rows: List[Dict[str, Any]] = []
    for g in ["SLC2A1", "PDK1", "PDK3", "CD36", "FABP4", "CPT1A", "PPARA", "PLIN2", "ACSL4", "HIF1A", "VEGFA", "LDHA", "CERS6"]:
        if g in epi_pb.columns:
            rho, pv = stats.spearmanr(epi_pb["PDK4"].values, epi_pb[g].values)
            corr_rows.append({"target_gene": g, "n_patients": int(len(epi_pb)), "spearman_rho": float(rho), "p_value": float(pv)})
    corr_df = pd.DataFrame(corr_rows)
    corr_df["fdr_q_value"] = stats.false_discovery_control(corr_df["p_value"].values, method="bh")
    corr_df = corr_df.sort_values("p_value").reset_index(drop=True)
    corr_df.to_csv(out_dir / "cs1_gse202051_pdk4_correlations.csv", index=False)

    shared_pids = epi_pb.index.intersection(endo_pb.index)
    coup_rows: List[Dict[str, Any]] = []
    for eg in ["PDK4", "CD36", "FABP4", "CPT1A", "HIF1A", "SLC2A1"]:
        for ng in ["HSPA5", "TXNIP", "DDIT3", "ATF4", "BAX"]:
            if eg in epi_pb.columns and ng in endo_pb.columns:
                rho, pv = stats.spearmanr(epi_pb.loc[shared_pids, eg].values, endo_pb.loc[shared_pids, ng].values)
                coup_rows.append({
                    "epithelial_gene": eg,
                    "endocrine_gene": ng,
                    "n_patients": int(len(shared_pids)),
                    "spearman_rho": float(rho),
                    "p_value": float(pv),
                })
    coup_df = pd.DataFrame(coup_rows).sort_values("p_value").reset_index(drop=True)
    coup_df.to_csv(out_dir / "cs1_gse202051_epi_endo_coupling.csv", index=False)

    # Werba et al. (2023) External Validation Cohort
    werba_path = data_dir / "Werba2023_processed_stitched.h5ad"
    werba_genes = list(dict.fromkeys(pdac_genes + ["EPCAM", "KRT19", "MUC1"]))
    adata_werba, werba_slice_stats = load_h5ad_sliced(
        werba_path, target_genes=werba_genes, prefer_raw=True, preserve_obsp=True
    )
    treated_patients = {
        "P02", "P03", "P05", "P06", "P07", "P08", "P09", "P11", "P12",
        "P14", "P15", "P16", "P18", "P19", "P21", "P22", "P23", "P25", "P26",
    }
    naive_patients = {"P01", "P04", "P10", "P13", "P17", "P20", "P24", "P27"}

    def _map_werba_tx(sid: str) -> str:
        for p in treated_patients:
            if p in sid:
                return "Chemotherapy"
        for p in naive_patients:
            if p in sid:
                return "Treatment-Naive"
        return "Unknown"

    adata_werba.obs["Treatment_Status"] = adata_werba.obs["Sample_ID"].astype(str).apply(_map_werba_tx)
    sc.tl.leiden(adata_werba, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
    cl_means = _cluster_means(adata_werba, ["EPCAM", "KRT19", "MUC1", "CHGA", "INS", "GCG"])
    epi_score = cl_means[["EPCAM", "KRT19", "MUC1"]].mean(axis=1)
    endo_score = cl_means[["CHGA", "INS", "GCG"]].mean(axis=1)
    epi_clusters = epi_score[epi_score >= 1.5].index.tolist()
    if not epi_clusters:
        epi_clusters = [str(epi_score.idxmax())]
    endo_cluster = str(endo_score.idxmax())

    adata_werba.obs["werba_compartment"] = np.where(
        adata_werba.obs["leiden"].astype(str) == endo_cluster,
        "Endocrine",
        np.where(adata_werba.obs["leiden"].astype(str).isin(epi_clusters), "Epithelial", "Other"),
    )
    werba_frames: List[pd.DataFrame] = []
    for comp, min_c in (("Epithelial", 10), ("Endocrine", 2)):
        try:
            w_de, _ = run_pseudobulk_de(
                adata_werba,
                genes=pdac_genes,
                group_col="Treatment_Status",
                group_a="Chemotherapy",
                group_b="Treatment-Naive",
                sample_col="Sample_ID",
                subset_col="werba_compartment",
                subset_val=comp,
                min_cells_per_sample=min_c,
                is_log1p=True,
            )
            werba_frames.append(w_de)
        except ValueError as err:
            print(f"Werba {comp} pseudobulk skipped: {err}")

    werba_pb_df = pd.concat(werba_frames, ignore_index=True) if werba_frames else pd.DataFrame()
    werba_pb_df.to_csv(out_dir / "cs1_werba2023_pseudobulk_de.csv", index=False)

    # ==================================================================
    # 2. MODULE 3: Sullivan Murine TIF vs Measured Plasma + ST004767 Human Plasma (N=210)
    # ==================================================================
    sullivan_candidates = [
        get_data_dir() / "cs1_pdac" / "elife-44235-fig2-data1-v2.xlsx",
        data_dir / "elife-44235-fig2-data1-v2.xlsx",
        arch_dir / "elife-44235-fig2-data1-v2.xlsx",
    ]
    sullivan_matched = next((p for p in sullivan_candidates if p.exists()), None)
    if sullivan_matched is not None:
        tif_raw, tif_summary = load_sullivan_tif_excels([sullivan_matched])
    else:
        tif_raw, tif_summary = load_sullivan_tif_excels(
            [arch_dir / "elife-44235-fig5-data1-v2.xlsx", arch_dir / "elife-44235-fig6-data1-v2.xlsx"]
        )
    tif_raw.to_csv(out_dir / "cs1_sullivan_tif_raw.csv", index=False)
    tif_summary.to_csv(out_dir / "cs1_sullivan_tif_summary.csv", index=False)

    plasma_frames: List[pd.DataFrame] = []
    plasma_qc_medians: Dict[str, float] = {}
    for an_id, mode_lbl in (("AN008060", "HILIC_POS"), ("AN008061", "HILIC_NEG")):
        mat_p, meta_p, qc_cv = fetch_metabolomics_workbench_analysis(an_id, "ST004767", cache_dir=cache_dir)
        plasma_qc_medians[an_id] = float(qc_cv.median())
        bio_mask = meta_p["Disease Status"].astype(str) != "QC"
        mat_bio = mat_p.loc[bio_mask]
        meta_bio = meta_p.loc[bio_mask]

        # Test only features present in >=25 samples per group (avoid sparse empty columns)
        pdac_idx = meta_bio["Disease Status"].astype(str) == "Pancreatic adenocarcinoma"
        ctrl_idx = meta_bio["Disease Status"].astype(str) == "CONTROL"
        cp_idx = meta_bio["Disease Status"].astype(str) == "Chronic Pancreatitis"
        keep_cols = [
            c for c in mat_bio.columns
            if mat_bio.loc[pdac_idx, c].notna().sum() >= 25
            and mat_bio.loc[ctrl_idx, c].notna().sum() >= 25
            and mat_bio.loc[cp_idx, c].notna().sum() >= 20
        ]
        mat_f = mat_bio[keep_cols]

        de_ctrl = run_differential_metabolites(
            mat_f, meta_bio, group_col="Disease Status", group_a="Pancreatic adenocarcinoma", group_b="CONTROL"
        )
        de_ctrl["comparison"] = "PDAC_vs_Control"
        de_ctrl["analysis_id"] = an_id
        de_ctrl["mode"] = mode_lbl
        de_ctrl["qc_cv_pct"] = de_ctrl["feature"].map(qc_cv.to_dict())

        de_cp = run_differential_metabolites(
            mat_f, meta_bio, group_col="Disease Status", group_a="Pancreatic adenocarcinoma", group_b="Chronic Pancreatitis"
        )
        de_cp["comparison"] = "PDAC_vs_ChronicPancreatitis"
        de_cp["analysis_id"] = an_id
        de_cp["mode"] = mode_lbl
        de_cp["qc_cv_pct"] = de_cp["feature"].map(qc_cv.to_dict())
        plasma_frames.extend([de_ctrl, de_cp])

    plasma_df = pd.concat(plasma_frames, ignore_index=True)
    plasma_df.to_csv(out_dir / "cs1_st004767_human_plasma_de.csv", index=False)

    # ==================================================================
    # 3. GENERATE UNIFIED 300-DPI FIGURE 2 (Transcriptomics H1+H2 + TIF + ST004767 Plasma)
    # ==================================================================
    fig2 = plt.figure(figsize=(17.5, 13.0), dpi=300, facecolor="white")
    gs2 = fig2.add_gridspec(2, 2, wspace=0.28, hspace=0.36)

    # Panel A: GSE202051 UMAP
    ax2a = fig2.add_subplot(gs2[0, 0])
    plot_umap(
        adata_gse,
        color="broad_celltypes",
        z_order=["Fibroblast", "Epithelial", "Immune", "Endothelial", "Schwann", "Endocrine"],
        title="A. GSE202051 PDAC Atlas (193,431 Nuclei, 43 Patients)",
        ax=ax2a,
    )

    # Panel B (subgrid): Derek's Signature Multi-Omic DotPlot (Treated Epithelium) + PDK4 vs SLC2A1 Donor Scatter
    gs2b = gs2[0, 1].subgridspec(1, 2, wspace=0.42, width_ratios=[1.25, 1.0])
    ax2b_l = fig2.add_subplot(gs2b[0, 0])
    ax2b_r = fig2.add_subplot(gs2b[0, 1])

    randle_show = ["SLC2A1", "SLC16A3", "PDK1", "PDK3", "PDK4", "FABP4", "CD36", "PLIN2", "CPT1A"]
    r_sub = h2_epi_de.set_index("gene").reindex(randle_show)
    dp_c = pd.DataFrame(
        {"Treated vs\nUntreated": r_sub["log2fc"].values},
        index=randle_show,
    ).T
    dp_s = pd.DataFrame(
        {"Treated vs\nUntreated": np.clip(-np.log10(np.maximum(r_sub["mw_p_value"].values, 1e-12)), 0.0, 4.0)},
        index=randle_show,
    ).T
    dp_sig = pd.DataFrame(
        {"Treated vs\nUntreated": ["*" if float(q) < 0.05 else "" for q in r_sub["fdr_q_value"].values]},
        index=randle_show,
    ).T
    plot_multiomic_dotplot(
        color_df=dp_c.T,
        size_df=dp_s.T,
        sig_mask_df=dp_sig.T,
        cmap="RdYlBu_r",
        vmin=-2.5,
        vmax=3.6,
        center=0.0,
        color_label="log2FC",
        size_label="-log10(MW p)",
        title="B1. Epithelial Gene Changes\n(* FDR < 0.05)",
        style_preset="compact",
        dot_edge_lw=1.4,
        smallest_dot=55.0,
        largest_dot=540.0,
        size_vmax=4.0,
        ax=ax2b_l,
    )
    ax2b_l.set_xticklabels(["log2FC\n(Trt/Un)"], rotation=0, ha="center")

    is_trt_epi = np.array([epi_trt_map[p] == "Treated" for p in epi_pb.index])
    x_pdk4 = epi_pb["PDK4"].values
    y_glut1 = epi_pb["SLC2A1"].values
    ax2b_r.scatter(x_pdk4[~is_trt_epi], y_glut1[~is_trt_epi], c="#2c3e50", s=45, alpha=0.85, edgecolors="black", linewidths=0.5, label="Untreated (n=18)")
    ax2b_r.scatter(x_pdk4[is_trt_epi], y_glut1[is_trt_epi], c="#e67e22", s=45, alpha=0.85, edgecolors="black", linewidths=0.5, label="Treated (n=25)")
    slope, intercept = np.polyfit(x_pdk4, y_glut1, 1)
    xs = np.linspace(x_pdk4.min(), x_pdk4.max(), 50)
    ax2b_r.plot(xs, slope * xs + intercept, "r--", lw=1.3)
    rho_slc = float(corr_df.set_index("target_gene").loc["SLC2A1", "spearman_rho"])
    p_slc = float(corr_df.set_index("target_gene").loc["SLC2A1", "p_value"])
    rho_cd36 = float(corr_df.set_index("target_gene").loc["CD36", "spearman_rho"])
    ax2b_r.set_xlabel("Epithelial PDK4 (log-normalized)", fontsize=8.5)
    ax2b_r.set_ylabel("Epithelial SLC2A1 / GLUT1", fontsize=8.5)
    ax2b_r.set_title(f"B2. Epithelial PDK4 vs. SLC2A1 (n = 43)\nSLC2A1 rho={rho_slc:+.2f} (p={p_slc:.1e}); CD36 rho={rho_cd36:+.2f}", fontsize=9.0, fontweight="bold")
    ax2b_r.legend(loc="lower left", fontsize=7.5, frameon=True)
    ax2b_r.grid(True, linestyle=":", alpha=0.3)

    # Panel C: Sullivan et al. (2019) Bulk TIF LC-MS vs Measured Matched Murine Plasma
    ax2c = fig2.add_subplot(gs2[1, 0])
    plot_tif_vs_plasma(tif_summary, title="C. Mouse Tumor Fluid vs. Matched Blood Plasma (Sullivan et al., 2019)", ax=ax2c)

    # Panel D: ST004767 Human Plasma (N=210) Key Randle Lipid/FFA/LPC/Purine Panel
    ax2d = fig2.add_subplot(gs2[1, 1])
    target_plasma_panel = [
        ("Hexadecenedioylcarnitine (Car(16:1-O2))", "Acylcarnitine Car(16:1-O2)"),
        ("cis-9-Palmitoleic acid", "Palmitoleic acid (FFA 16:1)"),
        ("Palmitoleylcarnitine (Car(16:1))", "Palmitoleylcarnitine Car(16:1)"),
        ("Inosine", "Inosine (Hypoxic purine)"),
        ("Xanthine", "Xanthine (Hypoxic purine)"),
        ("Hypoxanthine", "Hypoxanthine (Hypoxic purine)"),
        ("Arachidonic acid (AA)", "Arachidonic acid (FFA 20:4)"),
        ("LPC(18:0/0:0)", "LPC(18:0)"),
        ("LPC(18:2/0:0)", "LPC(18:2)"),
        ("LPC(20:0)", "LPC(20:0)"),
        ("1-Lignoceroyl-2-hydroxy-sn-glycero-3-phosphocholine", "LPC(24:0)"),
    ]
    p_ctrl = plasma_df[plasma_df["comparison"] == "PDAC_vs_Control"].set_index("feature")
    p_cp = plasma_df[plasma_df["comparison"] == "PDAC_vs_ChronicPancreatitis"].set_index("feature")
    pl_rows = []
    for raw_n, nice_n in target_plasma_panel:
        if raw_n in p_ctrl.index:
            pl_rows.append({
                "label": nice_n,
                "lfc_ctrl": float(p_ctrl.loc[raw_n, "log2fc"]),
                "fdr_ctrl": float(p_ctrl.loc[raw_n, "fdr_q_value"]),
                "lfc_cp": float(p_cp.loc[raw_n, "log2fc"]) if raw_n in p_cp.index else np.nan,
                "fdr_cp": float(p_cp.loc[raw_n, "fdr_q_value"]) if raw_n in p_cp.index else np.nan,
            })
    df_pl_plot = pd.DataFrame(pl_rows)
    yp = np.arange(len(df_pl_plot))
    h_b = 0.36
    ax2d.barh(yp - h_b / 2, df_pl_plot["lfc_ctrl"], height=h_b, color="#c0392b", alpha=0.85, edgecolor="black", lw=0.6, label="PDAC (n=50) vs Control (n=51)")
    ax2d.barh(yp + h_b / 2, df_pl_plot["lfc_cp"], height=h_b, color="#2980b9", alpha=0.85, edgecolor="black", lw=0.6, label="PDAC (n=50) vs Chronic Panc. (n=39)")
    ax2d.axvline(0.0, color="black", lw=1.0)
    ax2d.set_yticks(yp)
    ax2d.set_yticklabels(df_pl_plot["label"], fontsize=8.0)
    ax2d.invert_yaxis()
    ax2d.set_xlabel("Plasma log2 Fold Change (ST004767, QC CV < 7%)")
    ax2d.set_title("D. Human PDAC Blood Plasma Lipids & Purines (ST004767, N=210)", fontweight="bold")
    ax2d.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2d.grid(True, axis="x", linestyle=":", alpha=0.35)

    fig2.suptitle(
        "Case Study 1: Human PDAC Gene Expression, Mouse Tumor Fluid, and Human Plasma",
        y=0.98,
        fontsize=14,
        fontweight="bold",
    )
    fig2_path = out_dir / "Figure2_PDAC_Transcriptomics_TIF.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # Figure 2 is now built above the spatial
    # section rather than below it. It draws only on Modules 1 and 3 and has no
    # dependency on the MALDI-MSI cubes, but it used to be generated after them
    # and was therefore unreachable whenever the imzML files were absent.
    # Reordering makes Figure 2 producible from the public data alone; only
    # Figure 3 and the spatial evidence still need the slice files.
    _required_imzml = [data_dir / f"{_s}-{_pol}.imzML"
                       for _s in ("T2", "T4", "T9", "T11", "T3", "T10")
                       for _pol in ("pos", "neg")]
    _missing_imzml = [f.name for f in _required_imzml if not f.exists()]
    if _missing_imzml:
        print("\n" + "=" * 72)
        print("Figure 2 written to:", fig2_path)
        print("=" * 72)
        print(f"Stopping before the spatial section: {len(_missing_imzml)} imzML")
        print(f"file(s) are not present, starting with {_missing_imzml[0]}.")
        print("Modules 1 and 3 ran in full and Figure 2 is complete.")
        print("Figure 3, the spatial evidence items and the CS1 scorecard need")
        print("the Wu et al. (2025) slice files in:", data_dir)
        print("=" * 72 + "\n")
        return

    # ==================================================================
    # 4. MODULE 2: Wu et al. (2025) 6-Slice Dual-Polarity MALDI-MSI Audit + H2 Spatial
    # ==================================================================
    samples = ["T2", "T4", "T9", "T11", "T3", "T10"]
    treatment_map = {
        "T2": "Untreated (Patient 1)",
        "T3": "Neoadjuvant Treated (Patient 2)",
        "T4": "Untreated (Patient 3)",
        "T9": "Untreated (Patient 4)",
        "T10": "Neoadjuvant Treated (Patient 5)",
        "T11": "Untreated (Patient 6)",
    }
    targets_pos = {
        "SM_d34_1": 725.56,
        "PC_36_1": 788.6,
        "Heme": 616.177,
        "Ceramide_d34_1": 560.501,
        "Hypoxanthine": 175.002,
        "LPC_20_3": 546.357,
    }
    targets_neg = {"Glucose": 215.03, "Lactate": 89.02, "HETE_15": 365.236, "Taurine": 124.007}

    t_cold0 = time.perf_counter()
    cubes_da: List[SpatialIonCube] = []
    for sid in samples:
        c = load_imzml_cube(
            data_dir / f"{sid}-pos.imzML",
            data_dir / f"{sid}-neg.imzML",
            targets_pos,
            targets_neg,
            sample_id=sid,
            tol=0.1,
            tol_mode="da",
            cache_dir=cache_dir,
            force_reload=True,
        )
        c.metadata["treatment"] = treatment_map[sid]
        cubes_da.append(c)
    cold_parse_6_s = time.perf_counter() - t_cold0

    t_warm0 = time.perf_counter()
    cubes_warm = [
        load_imzml_cube(
            data_dir / f"{sid}-pos.imzML",
            data_dir / f"{sid}-neg.imzML",
            targets_pos,
            targets_neg,
            sample_id=sid,
            tol=0.1,
            tol_mode="da",
            cache_dir=cache_dir,
            force_reload=False,
        )
        for sid in samples
    ]
    warm_cache_6_s = time.perf_counter() - t_warm0

    t_sl0 = time.perf_counter()
    for _ in range(5):
        for c in cubes_warm:
            run_pdac_spatial_slice(c, {"normalization": "raw", "compute_spatial_stats": False})
    slider_ms_per_slice = ((time.perf_counter() - t_sl0) / (5 * len(cubes_warm))) * 1000.0
    slider_ms_6_slices = slider_ms_per_slice * len(cubes_warm)

    raw_results = [
        run_pdac_spatial_slice(
            c,
            {"normalization": "raw", "treatment_label": treatment_map[c.sample_id], "n_permutations": 1000},
        )
        for c in cubes_da
    ]
    df_raw = pd.DataFrame([r["stats"] for r in raw_results])
    df_raw.to_csv(out_dir / "cs1_spatial_raw_audit.csv", index=False)

    legacy_df = pd.read_csv(data_dir / "Cohort_Pathogenesis_Stats.csv")
    merged = df_raw.merge(legacy_df, on="Sample", suffixes=("_moth", "_legacy"))
    max_px_diff = int(
        max(
            (merged["Surviving_Mass_px_moth"] - merged["Surviving_Mass_px_legacy"]).abs().max(),
            (merged["Senescent_Mass_px_moth"] - merged["Senescent_Mass_px_legacy"]).abs().max(),
            (merged["Necrotic_Mass_px_moth"] - merged["Necrotic_Mass_px_legacy"]).abs().max(),
        )
    )
    max_pct_diff = float(
        max(
            (merged["Surviving_pct_moth"] - merged["Surviving_pct_legacy"]).abs().max(),
            (merged["Senescent_pct_moth"] - merged["Senescent_pct_legacy"]).abs().max(),
            (merged["Necrotic_pct_moth"] - merged["Necrotic_pct_legacy"]).abs().max(),
            (merged["Dead_Pct_Starved_moth"] - merged["Dead_Pct_Starved_legacy"]).abs().max(),
            (merged["Dead_Pct_Unstarved_moth"] - merged["Dead_Pct_Unstarved_legacy"]).abs().max(),
        )
    )
    if max_px_diff != 0 or max_pct_diff > 1e-6:
        raise AssertionError(f"Legacy equivalence check failed: {max_px_diff}, {max_pct_diff}")

    cubes_ppm = [
        load_imzml_cube(
            data_dir / f"{sid}-pos.imzML",
            data_dir / f"{sid}-neg.imzML",
            targets_pos,
            targets_neg,
            sample_id=sid,
            tol=50.0,
            tol_mode="ppm",
            cache_dir=cache_dir,
        )
        for sid in samples
    ]

    norm_summary_rows: List[Dict[str, Any]] = []
    regime_tables: Dict[str, pd.DataFrame] = {}
    for label, cube_set, nm in (
        ("Raw (+/-0.1 Da)", cubes_da, "raw"),
        ("TIC (+/-0.1 Da)", cubes_da, "tic"),
        ("RMS (+/-0.1 Da)", cubes_da, "rms"),
        ("Median (+/-0.1 Da)", cubes_da, "median"),
        ("Raw (+/-50 ppm)", cubes_ppm, "raw"),
        ("TIC (+/-50 ppm)", cubes_ppm, "tic"),
    ):
        res_list = [
            run_pdac_spatial_slice(
                c,
                {"normalization": nm, "treatment_label": treatment_map[c.sample_id], "n_permutations": 500},
            )
            for c in cube_set
        ]
        df_r = pd.DataFrame([r["stats"] for r in res_list])
        regime_tables[label] = df_r
        cohort_r = run_cohort_spatial_stats(df_r)
        # Same prediction as the scorecard's spatial
        # item, so it reads the same card entry rather than repeating the
        # comparison here.
        regime_score = score_against_card(
            card,
            "Islet_Death_Starved_vs_Unstarved",
            float(cohort_r["paired_t_p"]),
            float(cohort_r["mean_dead_starved_pct"] - cohort_r["mean_dead_unstarved_pct"]),
            effect_size=float(cohort_r["paired_cohens_d"]),
            effect_unit="cohens_d",
        )
        norm_summary_rows.append(
            {
                "Regime": label,
                "Mean_Surviving_pct": cohort_r["mean_surviving_pct"],
                "Mean_Senescent_pct": cohort_r["mean_senescent_pct"],
                "Mean_Necrotic_pct": cohort_r["mean_necrotic_pct"],
                "Mean_Dead_Starved_pct": cohort_r["mean_dead_starved_pct"],
                "Mean_Dead_Unstarved_pct": cohort_r["mean_dead_unstarved_pct"],
                "Paired_t_stat": cohort_r["paired_t_stat"],
                "Paired_t_p": cohort_r["paired_t_p"],
                "Wilcoxon_p": cohort_r["wilcoxon_p"],
                "Cohens_d": cohort_r["paired_cohens_d"],
                "Mean_Jaccard": float(df_r["PosNeg_Jaccard"].mean()),
                "Mean_Moran_Glc": float(df_r["moran_glc_i"].mean()),
                "H1_Verdict": regime_score["verdict"],
            }
        )
    df_regimes = pd.DataFrame(norm_summary_rows)
    df_regimes.to_csv(out_dir / "cs1_normalization_regimes_comparison.csv", index=False)
    regime_tables["TIC (+/-0.1 Da)"].to_csv(out_dir / "cs1_spatial_tic_audit.csv", index=False)

    sweep_raw = run_threshold_sensitivity_sweep(cubes_da, base_params={"normalization": "raw"})
    sweep_raw["Normalization"] = "Raw"
    sweep_tic = run_threshold_sensitivity_sweep(cubes_da, base_params={"normalization": "tic"})
    sweep_tic["Normalization"] = "TIC"
    df_sweep_all = pd.concat([sweep_raw, sweep_tic], ignore_index=True)
    df_sweep_all.to_csv(out_dir / "cs1_sensitivity_sweep.csv", index=False)

    raw_cohort = run_cohort_spatial_stats(df_raw)
    direction_flips = any(df_regimes["H1_Verdict"] != "Refuted")

    # H2 Non-Circular Spatial Check & Quantitative Low-Mass Dopamine Artifact Audit
    targets_pos_h2 = {**targets_pos, "Dopamine": 176.0679}
    targets_neg_h2 = {
        **targets_neg,
        "Hypoxanthine_neg": 135.0312,
        "Palmitate": 255.2330,
        "Linoleate": 279.2330,
        "Oleate": 281.2486,
        "Arachidonate": 303.2330,
    }
    h2_audit_rows = []
    for sid, r_res in zip(samples, raw_results):
        c_h2 = load_imzml_cube(
            data_dir / f"{sid}-pos.imzML",
            data_dir / f"{sid}-neg.imzML",
            targets_pos_h2,
            targets_neg_h2,
            sample_id=sid,
            tol=0.1,
            tol_mode="da",
            cache_dir=cache_dir,
        )
        h2_audit_rows.append(run_pdac_h2_spatial_audit(c_h2, r_res))

    df_h2_full = pd.DataFrame(h2_audit_rows)
    df_nc = df_h2_full[["Sample", "n_islet_px", "n_lpc_hi_px", "hypoxN_in_hiLPC_fc", "lac_in_hiLPC_fc", "glc_in_hiLPC_fc", "ffa_in_hiLPC_fc", "cer_in_hiLPC_fc"]]
    df_art = df_h2_full[["Sample", "dop_in_heme_pct", "dop_vs_SM_jaccard", "naive_dop_dead_starved", "naive_dop_dead_unstarved", "moth_dead_starved", "moth_dead_unstarved"]]
    df_nc.to_csv(out_dir / "cs1_spatial_h2_noncircular.csv", index=False)
    df_art.to_csv(out_dir / "cs1_spatial_dopamine_artifact.csv", index=False)

    nc_summary = []
    for col, lbl in (
        ("hypoxN_in_hiLPC_fc", "Hypoxanthine [M-H]-"),
        ("lac_in_hiLPC_fc", "Lactate [M-H]-"),
        ("glc_in_hiLPC_fc", "Glucose [M+Cl]-"),
        ("ffa_in_hiLPC_fc", "Summed FFAs (C16:0–C20:4)"),
        ("cer_in_hiLPC_fc", "Ceramide d34:1 [M+Na]+"),
    ):
        lfc = np.log2(np.clip(df_nc[col].values, 1e-6, None))
        t_v, p_v = stats.ttest_1samp(lfc, 0.0)
        nc_summary.append({
            "marker": lbl,
            "col": col,
            "mean_fc": float(df_nc[col].mean()),
            "sem_fc": float(df_nc[col].sem()),
            "mean_log2fc": float(lfc.mean()),
            "t_stat": float(t_v),
            "p_value": float(p_v),
        })
    df_nc_sum = pd.DataFrame(nc_summary)

    # ==================================================================
    # 5. GENERATE UNIFIED 300-DPI FIGURE 3 (Spatial Refutation + H2 + Dopamine Artifact)
    # ==================================================================
    fig3_panels = plot_pdac_5panel(
        [raw_results[0], raw_results[4], raw_results[2]],
        title="Representative Human PDAC Tissue Imaging Maps (T2, T9, T3)",
    )
    fig3_panels.savefig(out_dir / "Figure3S_PDAC_Representative_5Panels.png", dpi=300, bbox_inches="tight")
    plt.close(fig3_panels)

    fig3 = plt.figure(figsize=(17.5, 13.0), dpi=300, facecolor="white")
    gs3 = fig3.add_gridspec(2, 2, wspace=0.30, hspace=0.38)

    # Panel A: Slice T3 Bivariate Gating
    ax3a = fig3.add_subplot(gs3[0, 0])
    t3_res = raw_results[4]
    t3_arr = t3_res["arrays"]
    tm3 = t3_arr["tissue_mask"]
    gv3, lv3 = t3_arr["glc_norm_full"][tm3], t3_arr["lac_norm_full"][tm3]
    act3 = (gv3 > 0.02) | (lv3 > 0.02)
    ax3a.hexbin(gv3[act3], lv3[act3], gridsize=36, cmap="Greys", mincnt=1, alpha=0.45)
    ax3a.scatter(t3_arr["sen_glc"], t3_arr["sen_lac"], c="magenta", s=12, alpha=0.75, label="Stressed Border")
    ax3a.scatter(t3_arr["surv_glc"], t3_arr["surv_lac"], c="cyan", edgecolors="black", linewidths=0.3, s=12, alpha=0.8, label="Intact Islets")
    ax3a.axvline(0.25, color="red", linestyle="--", linewidth=1.2, label="Low-Glucose Zone (<0.25)")
    ax3a.axhline(0.50, color="orange", linestyle="--", linewidth=1.2)
    ax3a.set_xlim(-0.04, 1.12)
    ax3a.set_ylim(-0.04, 1.12)
    ax3a.set_xlabel("Relative Glucose Enrichment")
    ax3a.set_ylabel("Relative Lactate Enrichment")
    ax3a.set_title(
        f"A. Example Slice Pixel Classification ({t3_res['stats']['Sample']}, Treated)\n"
        f"Injured in Low-Glucose Zones: {t3_res['stats']['Dead_Pct_Starved']:.1f}% vs. Normal: {t3_res['stats']['Dead_Pct_Unstarved']:.1f}%",
        fontweight="bold",
    )
    ax3a.legend(loc="upper right", fontsize=8)
    ax3a.grid(True, linestyle=":", alpha=0.3)

    # Panel B: Normalization & Mass-Tolerance Sensitivity Audit Across All 6 Regimes
    ax3b = fig3.add_subplot(gs3[0, 1])
    y_pos = np.arange(len(df_regimes))
    h_bar = 0.36
    ax3b.barh(y_pos - h_bar / 2, df_regimes["Mean_Dead_Starved_pct"], height=h_bar, color="#c0392b", alpha=0.85, edgecolor="black", label="Low-Glucose Zone (<0.25)")
    ax3b.barh(y_pos + h_bar / 2, df_regimes["Mean_Dead_Unstarved_pct"], height=h_bar, color="#2980b9", alpha=0.85, edgecolor="black", label="Normal-Glucose Zone (>=0.25)")
    for i, r in df_regimes.iterrows():
        mx = max(r["Mean_Dead_Starved_pct"], r["Mean_Dead_Unstarved_pct"])
        ax3b.text(mx + 0.8, i, f"{r['H1_Verdict']} (p={r['Paired_t_p']:.3g})", va="center", fontsize=7.8, fontweight="bold")
    ax3b.set_yticks(y_pos)
    ax3b.set_yticklabels(df_regimes["Regime"], fontsize=8.5)
    ax3b.invert_yaxis()
    ax3b.set_ylim(len(df_regimes) + 0.55, -0.5)
    ax3b.set_xlim(0, 66)
    ax3b.set_xlabel("Mean % Damaged Islet Pixels Across 6 Tumors")
    ax3b.set_title(
        f"B. H1 Check Across 4 Scaling Methods & 2 Mass Windows\n"
        f"Raw paired t={raw_cohort['paired_t_stat']:.3f} (p={raw_cohort['paired_t_p']:.4f}), d={raw_cohort['paired_cohens_d']:.2f}",
        fontweight="bold",
    )
    ax3b.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True)
    ax3b.grid(True, axis="x", linestyle=":", alpha=0.35)

    # Panel C: Non-Circular H2 Spatial Check (High LPC 20:3 Lysis vs Low LPC inside Islets)
    ax3c = fig3.add_subplot(gs3[1, 0])
    y_nc = np.arange(len(df_nc_sum))
    cols_nc = ["#c0392b" if (p < 0.05 and fc > 1.0) else ("#2980b9" if p < 0.05 else "#7f8c8d") for fc, p in zip(df_nc_sum["mean_fc"], df_nc_sum["p_value"])]
    ax3c.barh(y_nc, df_nc_sum["mean_log2fc"], color=cols_nc, alpha=0.88, edgecolor="black", height=0.52)
    ax3c.axvline(0.0, color="black", lw=1.0)
    for i, r in df_nc_sum.iterrows():
        x_txt = r["mean_log2fc"] + (0.04 if r["mean_log2fc"] >= 0 else -0.04)
        ha = "left" if r["mean_log2fc"] >= 0 else "right"
        ax3c.text(x_txt, i, f"{r['mean_fc']:.2f}x (p={r['p_value']:.3g})", va="center", ha=ha, fontsize=8.2, fontweight="bold")
    ax3c.set_yticks(y_nc)
    ax3c.set_yticklabels(df_nc_sum["marker"], fontsize=8.5)
    ax3c.invert_yaxis()
    ax3c.set_xlim(-2.0, 0.95)
    ax3c.set_xlabel("Mean log2 Fold Change (Damaged vs. Intact Islet Pixels, N=6)")
    ax3c.set_title("C. Independent Check of Damaged Islets (Border Set by LPC 20:3 Only)", fontweight="bold")
    ax3c.grid(True, axis="x", linestyle=":", alpha=0.35)

    # Panel D: Quantitative Low-Mass Dopamine (m/z 176.068) vs. SM d34:1 + Heme Artifact Trap
    ax3d = fig3.add_subplot(gs3[1, 1])
    x_pos = np.arange(4)
    vals_art = [
        df_art["naive_dop_dead_starved"].mean(),
        df_art["naive_dop_dead_unstarved"].mean(),
        df_art["moth_dead_starved"].mean(),
        df_art["moth_dead_unstarved"].mean(),
    ]
    sems_art = [
        df_art["naive_dop_dead_starved"].sem(),
        df_art["naive_dop_dead_unstarved"].sem(),
        df_art["moth_dead_starved"].sem(),
        df_art["moth_dead_unstarved"].sem(),
    ]
    ax3d.bar(x_pos, vals_art, yerr=sems_art, capsize=4, color=["#e74c3c", "#95a5a6", "#c0392b", "#2980b9"], edgecolor="black", alpha=0.88, width=0.56)
    for xp, v, s in zip(x_pos, vals_art, sems_art):
        ax3d.text(xp, v + s + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3d.axvline(1.5, color="black", linestyle=":", lw=1.0)
    ax3d.set_xticks(x_pos)
    ax3d.set_xticklabels(["Dopamine\nLow-Glc", "Dopamine\nNormal-Glc", "Islet Lipid\nLow-Glc", "Islet Lipid\nNormal-Glc"], fontsize=8.5)
    ax3d.set_ylim(0, 62)
    ax3d.set_ylabel("Mean % Damaged Pixels (N=6 ± SEM)")
    ax3d.set_title(
        f"D. Low-Mass Dopamine Proxy vs. Lipid-Defined Islets\n"
        f"Overlap Jaccard={df_art['dop_vs_SM_jaccard'].mean():.3f}; "
        f"{df_art['dop_in_heme_pct'].mean():.1f}% falls inside blood vessels",
        fontweight="bold",
    )
    ax3d.grid(True, axis="y", linestyle=":", alpha=0.35)

    fig3.suptitle(
        "Case Study 1: Pancreatic Tissue Mass-Spec Imaging Test of H1 and Marker Checks",
        y=0.98,
        fontsize=14,
        fontweight="bold",
    )
    fig3_path = out_dir / "Figure3_PDAC_Spatial_Refutation.png"
    fig3.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # ==================================================================
    # 6. BENCHMARK TABLE 3 & REPRODUCIBILITY BUNDLE
    # ==================================================================
    bench_rows = [
        {
            "Metric": "Peak Python Traced RAM on 37 GiB GSE202051.h5ad (29 genes)",
            "Legacy_Scripts": "OOM in R/Seurat; manual gene-slice script required",
            "MOTH_v1": f"{gse_slice_stats['peak_traced_mb']:.1f} MB traced RAM (process Peak RSS {gse_peak_rss_mb:.1f} MB) in {gse_slice_stats['elapsed_s']:.2f} s",
            "Value_Numeric": round(float(gse_slice_stats["peak_traced_mb"]), 2),
        },
        {
            "Metric": "Process Peak RSS After GSE202051 Slice (OS ru_maxrss)",
            "Legacy_Scripts": "OOM (>34.4 GB dense .X)",
            "MOTH_v1": f"{gse_peak_rss_mb:.1f} MB Peak RSS ({sys.platform})",
            "Value_Numeric": round(float(gse_peak_rss_mb), 2),
        },
        {
            "Metric": "GSE202051 Disk Footprint vs Loaded Slice",
            "Legacy_Scripts": f"{gse_disk_gb:.1f} GB HDF5 (34.4 GB dense .X)",
            "MOTH_v1": f"{gse_slice_stats['n_cells_loaded']} x {gse_slice_stats['n_genes_loaded']} via {gse_slice_stats['matrix_source']}",
            "Value_Numeric": round(float(gse_slice_stats["elapsed_s"]), 2),
        },
        {
            "Metric": "Werba2023 Out-of-Core Slice RAM (2.9 GiB .h5ad)",
            "Legacy_Scripts": "3030.0 MB naive AnnData .to_memory()",
            "MOTH_v1": f"{werba_slice_stats['peak_traced_mb']:.1f} MB traced RAM in {werba_slice_stats['elapsed_s']:.2f} s",
            "Value_Numeric": round(float(werba_slice_stats["peak_traced_mb"]), 2),
        },
        {
            "Metric": "6-Slice Dual-Polarity MALDI-MSI Cold Parse (12 imzML files)",
            "Legacy_Scripts": "Sequential per-ion loops re-parsed every script run",
            "MOTH_v1": f"{cold_parse_6_s:.2f} s single-pass cold parse + .npz cache write",
            "Value_Numeric": round(float(cold_parse_6_s), 3),
        },
        {
            "Metric": "6-Slice Dual-Polarity Cached Reload (.npz)",
            "Legacy_Scripts": "Not supported (full imzML re-parse each edit)",
            "MOTH_v1": f"{warm_cache_6_s * 1000.0:.1f} ms total ({(warm_cache_6_s / 6.0) * 1000.0:.1f} ms/slice)",
            "Value_Numeric": round(float(warm_cache_6_s * 1000.0), 2),
        },
        {
            "Metric": "Interactive Slider Re-Gating Latency (no full perm.)",
            "Legacy_Scripts": "Requires script edit and full rerun",
            "MOTH_v1": f"{slider_ms_per_slice:.1f} ms/slice ({slider_ms_6_slices:.1f} ms for 6 slices)",
            "Value_Numeric": round(float(slider_ms_per_slice), 2),
        },
        {
            "Metric": "Legacy Numerical Agreement Across All 6 PDAC Slices",
            "Legacy_Scripts": "Reference Cohort_Pathogenesis_Stats.csv",
            "MOTH_v1": f"max pixel diff = {max_px_diff}; max pct diff = {max_pct_diff:.2e}",
            "Value_Numeric": max_pct_diff,
        },
    ]
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(bench_dir / "benchmark_table3.csv", index=False)

    epi_pdk4 = gse_pb_df[
        (gse_pb_df["compartment"] == "Epithelial") & (gse_pb_df["comparison"] == "Treated_vs_Untreated") & (gse_pb_df["gene"] == "PDK4")
    ]
    endo_txnip = gse_pb_df[
        (gse_pb_df["compartment"] == "Endocrine") & (gse_pb_df["comparison"] == "Treated_vs_Untreated") & (gse_pb_df["gene"] == "TXNIP")
    ]
    glc_row = tif_summary[tif_summary["metabolite"] == "Glucose"].iloc[0]
    glc_lfc = float(glc_row["log2fc"])
    if glc_row.get("plasma_source") == "measured_matched":
        p_glc = float(glc_row["welch_p_value"])
        glc_d = float(glc_row["cohens_d"])
        glc_summary_txt = (
            f"TIF Glucose {float(glc_row['pct_change_vs_plasma']):+.1f}% vs measured plasma "
            f"(n={int(glc_row['n_samples'])} vs {int(glc_row['n_plasma'])}, Welch p={p_glc:.3e})"
        )
        glc_test_name = "Sullivan et al. (2019) Bulk TIF Glucose vs Matched Murine Plasma"
    else:
        glc_vals = tif_raw["glucose"].dropna().values
        glc_ref = 5500.0
        t_glc, p_glc = stats.ttest_1samp(glc_vals, glc_ref)
        glc_d = float((np.mean(glc_vals) - glc_ref) / np.std(glc_vals, ddof=1))
        glc_summary_txt = f"TIF Glucose {float(glc_row['pct_change_vs_plasma']):+.1f}% (n={len(glc_vals)}, p={p_glc:.3e})"
        glc_test_name = "Sullivan et al. (2019) Bulk TIF Glucose vs 5,500 uM Reference"

    # Non-ambiguous H1 Warburg/glucose-uptake discriminator (SLC2A1; PDK4 excluded as H1/H2-ambiguous)
    epi_slc = gse_pb_df[
        (gse_pb_df["compartment"] == "Epithelial") & (gse_pb_df["comparison"] == "Treated_vs_Untreated") & (gse_pb_df["gene"] == "SLC2A1")
    ]
    slc_q = float(epi_slc["fdr_q_value"].iloc[0])
    slc_mw_p = float(epi_slc["mw_p_value"].iloc[0])
    slc_fc = float(epi_slc["log2fc"].iloc[0])
    slc_d = float(epi_slc["cohens_d"].iloc[0])

    epi_q = float(epi_pdk4["fdr_q_value"].iloc[0])
    epi_mw_p = float(epi_pdk4["mw_p_value"].iloc[0])
    epi_fc = float(epi_pdk4["log2fc"].iloc[0])
    epi_d = float(epi_pdk4["cohens_d"].iloc[0])

    endo_q = float(endo_txnip["fdr_q_value"].iloc[0])
    endo_mw_p = float(endo_txnip["mw_p_value"].iloc[0])
    endo_fc = float(endo_txnip["log2fc"].iloc[0])
    endo_d = float(endo_txnip["cohens_d"].iloc[0])
    # Direction used to be typed in here as four
    # comparisons (epi_fc > 0, endo_fc > 0, mean glucose < 5500.0, starved >
    # unstarved). Those predictions, and the 5,500 uM bar, now live on the CS1
    # card and are read from there. The p-value each verdict uses is unchanged.
    #
    # Each verdict uses its own test's raw p-value. PDK4 and TXNIP used to be
    # judged on their q-value across every gene in the pseudobulk table; they
    # were named in advance, so that is the wrong family. summarize_scorecard
    # corrects across the four tests of H1 on this scorecard instead.
    def _card_score(key, p_verdict, observed, effect):
        sc = score_against_card(card, key, p_verdict, observed, effect_size=effect,
                                effect_unit="cohens_d")
        return {
            "effect_unit": "cohens_d",
            "direction_matches_h1": sc["direction_matches_h1"],
            "verdict": sc["verdict"],
            "warnings": sc["warnings"],
        }

    sp_death_gap = float(raw_cohort["mean_dead_starved_pct"] - raw_cohort["mean_dead_unstarved_pct"])

    ev_items = [
        EvidenceItem(
            modality="Transcriptomics",
            test_name="GSE202051 Pseudobulk Epithelial SLC2A1, the single gene scored for the Hypoxia_Warburg set (Treated n=25 vs Untreated n=18)",
            statistic_summary=f"Epithelial SLC2A1 log2FC={slc_fc:+.2f}, MW p={slc_mw_p:.4f} (genome-wide BH q={slc_q:.4f}); PDK4={epi_fc:+.2f} excluded as H1/H2-ambiguous",
            p_value=slc_mw_p,
            fdr_q_value=slc_q,
            effect_size=slc_d,
            **_card_score("Hypoxia_Warburg", slc_mw_p, slc_fc, slc_d),
        ),
        EvidenceItem(
            modality="Transcriptomics",
            test_name="GSE202051 Pseudobulk Endocrine TXNIP (Treated n=20 vs Untreated n=15)",
            statistic_summary=f"Endocrine TXNIP log2FC={endo_fc:+.2f}, MW p={endo_mw_p:.4f} (genome-wide BH q={endo_q:.4f})",
            p_value=endo_mw_p,
            fdr_q_value=endo_q,
            effect_size=endo_d,
            **_card_score("Islet_Stress_Death", endo_mw_p, endo_fc, endo_d),
        ),
        EvidenceItem(
            modality="Bulk Metabolomics",
            test_name=glc_test_name,
            statistic_summary=glc_summary_txt,
            p_value=float(p_glc),
            fdr_q_value=float(p_glc),
            effect_size=glc_d,
            **_card_score("TIF_Glucose_vs_Plasma", float(p_glc), glc_lfc, glc_d),
        ),
        EvidenceItem(
            modality="Spatial MALDI-MSI",
            test_name="Wu et al. (2025) N=6 Islet Starved vs Non-Starved Death",
            statistic_summary=(
                f"{raw_cohort['mean_dead_starved_pct']:.1f}% starved vs {raw_cohort['mean_dead_unstarved_pct']:.1f}% outside; "
                f"t={raw_cohort['paired_t_stat']:.3f}, p={raw_cohort['paired_t_p']:.4f}"
            ),
            p_value=float(raw_cohort["paired_t_p"]),
            fdr_q_value=None,
            effect_size=float(raw_cohort["paired_cohens_d"]),
            **_card_score(
                "Islet_Death_Starved_vs_Unstarved",
                float(raw_cohort["paired_t_p"]),
                sp_death_gap,
                float(raw_cohort["paired_cohens_d"]),
            ),
        ),
    ]
    scorecard = summarize_scorecard(card, ev_items)

    # Round 2 Hypothesis Card (exploratory): promote H2 (systemic Randle-cycle
    # lipotoxicity and purine hypoxia) to the primary claim on the 210-patient human
    # plasma cohort (ST004767, PDAC n=50 vs Control n=51) using MOTH's existing
    # card scoring engine, with no core-app special cases. The nine targets are the
    # panel Figure 2D already plots from this same cohort, so this scorecard
    # describes ST004767 rather than validating H2 on unseen data.
    r2_targets = {
        "Hexadecenedioylcarnitine (Car(16:1-O2))": "up",
        "Palmitoleylcarnitine (Car(16:1))": "up",
        "cis-9-Palmitoleic acid": "up",
        "Arachidonic acid (AA)": "up",
        "Inosine": "up",
        "Hypoxanthine": "up",
        "Xanthine": "up",
        "1-Lignoceroyl-2-hydroxy-sn-glycero-3-phosphocholine": "down",
        "LPC(20:0)": "down",
    }
    card_r2 = HypothesisCard(
        id="CS1_H2_PLASMA_EXPLORATORY",
        title="PDAC Round 2 (H2 Promoted, Exploratory): Systemic Lipid Overload & Purine Stress in Human Plasma",
        domain="Biomedical",
        h1_statement=(
            "Systemic Randle-cycle lipotoxicity and hypoxic purine stress raise circulating "
            "acylcarnitines, free fatty acids, and purine breakdown products while lowering "
            "lysophosphatidylcholines in human PDAC plasma relative to healthy controls."
        ),
        h0_or_h2_statement=(
            "No systematic lipid-overload or purine-stress shift differentiates human PDAC "
            "plasma from healthy controls (ST004767, QC CV < 7%)."
        ),
        null_models=["H0 (Analytical Drift): Pooled QC variability or missingness drives apparent differences."],
        target_compartments=["Human Plasma"],
        condition_groups=["PDAC (n=50)", "Healthy Control (n=51)"],
        marker_genes={},
        predicted_directions=dict(r2_targets),
        metabolite_targets=[{"name": k, "expected_direction": v} for k, v in r2_targets.items()],
        notes=(
            "Exploratory, not validation. ST004767 (frozen snapshot) is a separate cohort from the "
            "GSE202051 tissue, but these nine targets are the panel already plotted from it in "
            "Figure 2D, so the card was written with this data in view. Validating the systemic "
            "plasma arm of H2 needs a plasma cohort not used to choose the targets; local "
            "tissue-level islet killing still requires matched longitudinal biopsies."
        ),
    )
    pl_ctrl = plasma_df[plasma_df["comparison"] == "PDAC_vs_Control"].set_index("feature")
    ev_items_r2: List[EvidenceItem] = []
    for feat, exp_dir in r2_targets.items():
        if feat not in pl_ctrl.index:
            continue
        row_r2 = pl_ctrl.loc[feat]
        if isinstance(row_r2, pd.DataFrame):
            row_r2 = row_r2.iloc[0]
        p_r2 = float(row_r2["welch_p_value"])
        lfc_r2 = float(row_r2["log2fc"])
        d_r2 = float(row_r2["cohens_d"])
        sc_r2 = score_against_card(card_r2, feat, p_r2, lfc_r2, effect_size=d_r2, effect_unit="cohens_d")
        ev_items_r2.append(
            EvidenceItem(
                modality="Human Plasma LC-MS (ST004767)",
                test_name=f"PDAC vs Control: {feat} (predicted {exp_dir})",
                statistic_summary=f"log2FC={lfc_r2:+.2f}, Cohen's d={d_r2:+.2f}, Welch p={p_r2:.2e}",
                p_value=p_r2,
                fdr_q_value=None,
                effect_size=d_r2,
                effect_unit="cohens_d",
                direction_matches_h1=sc_r2["direction_matches_h1"],
                verdict=sc_r2["verdict"],
                warnings=[
                    "Exploratory: target chosen from the Figure 2D panel of this same cohort; "
                    "scored on the data it was chosen from."
                ] + sc_r2["warnings"],
            )
        )
    scorecard_r2 = summarize_scorecard(card_r2, ev_items_r2)
    r2_summary = {
        "card_id": card_r2.id,
        "fingerprint_sha256": card_fingerprint(card_r2)["digest"],
        "overall_verdict": scorecard_r2.overall_verdict,
        "n_supported": sum(1 for it in scorecard_r2.items if it.verdict == "Supported"),
        "n_total": len(scorecard_r2.items),
        "items": [asdict(it) for it in scorecard_r2.items],
    }
    manifest = generate_manifest_json(
        card,
        {
            "module1_transcriptomics": {
                "source_type": "h5ad",
                "path": str(gse_path),
                "genes": pdac_genes,
                "obs_filter_col": "broad_celltypes",
                "exclude_values": ["unknown"],
                "group_col": "new_treatment",
                "group_a": "CRTl",
                "group_b": "Untreated",
                "sample_col": "pid",
            },
            "module2_spatial_msi": {
                "mode": "pdac",
                "tol": 0.1,
                "tol_mode": "da",
                "targets_pos": targets_pos,
                "targets_neg": targets_neg,
                "pdac_params": {k: v for k, v in DEFAULT_PDAC_PARAMS.items() if k != "treatment_label"},
                "slices": [
                    {
                        "sample_id": sid,
                        "pos_path": str(data_dir / f"{sid}-pos.imzML"),
                        "neg_path": str(data_dir / f"{sid}-neg.imzML"),
                        "treatment": treatment_map[sid],
                    }
                    for sid in samples
                ],
            },
            "module3_tabular_omics": {
                "source_type": "metabolomics_workbench",
                "study_id": "ST004767",
                "analysis_id": "AN008060",
                "cache_dir": str(cache_dir),
                "impute": "half_min",
                "log2": True,
                "scaling": "pareto",
                "group_col": "Disease Status",
                "group_a": "Pancreatic adenocarcinoma",
                "group_b": "CONTROL",
            },
        },
        scorecard=scorecard,
    )
    build_reproducibility_bundle(
        out_dir / "cs1_reproducibility_bundle.zip",
        manifest,
        figures={
            "Figure2_PDAC_Transcriptomics_TIF": fig2_path.read_bytes(),
            "Figure3_PDAC_Spatial_Refutation": fig3_path.read_bytes(),
        },
        tables={
            "cs1_gse202051_pseudobulk_de": gse_pb_df,
            "cs1_gse202051_h2_randle_de": h2_epi_de,
            "cs1_gse202051_pdk4_correlations": corr_df,
            "cs1_gse202051_epi_endo_coupling": coup_df,
            "cs1_st004767_human_plasma_de": plasma_df,
            "cs1_sullivan_tif_summary": tif_summary,
            "cs1_spatial_raw_audit": df_raw,
            "cs1_normalization_regimes_comparison": df_regimes,
            "cs1_sensitivity_sweep": df_sweep_all,
            "cs1_spatial_h2_noncircular": df_nc,
            "cs1_spatial_dopamine_artifact": df_art,
            "benchmark_table3": df_bench,
        },
    )

    summary = {
        "gse202051_slice": {
            "disk_gb": round(float(gse_disk_gb), 2),
            "peak_traced_mb": round(float(gse_slice_stats["peak_traced_mb"]), 2),
            "peak_rss_mb": round(float(gse_peak_rss_mb), 2),
            "elapsed_s": round(float(gse_slice_stats["elapsed_s"]), 2),
            "n_cells_loaded": gse_slice_stats["n_cells_loaded"],
            "n_genes_loaded": gse_slice_stats["n_genes_loaded"],
            "n_patients_total": int(adata_gse.obs["pid"].nunique()),
        },
        "werba2023_slice": {
            "peak_traced_mb": round(float(werba_slice_stats["peak_traced_mb"]), 2),
            "elapsed_s": round(float(werba_slice_stats["elapsed_s"]), 2),
            "epi_clusters": epi_clusters,
            "endo_cluster": endo_cluster,
            "n_endo_cells": int((adata_werba.obs["werba_compartment"] == "Endocrine").sum()),
            "n_epi_cells": int((adata_werba.obs["werba_compartment"] == "Epithelial").sum()),
        },
        "gse202051_h2_randle_key_de": h2_epi_de[
            h2_epi_de["gene"].isin(["PDK4", "CD36", "FABP4", "SLC2A1", "PDK1", "PDK3", "HIF1A", "ATF4", "CPT1A"])
        ][["gene", "log2fc", "welch_p_value", "mw_p_value", "fdr_q_value"]].to_dict(orient="records"),
        "gse202051_pdk4_correlations": corr_df.head(8).to_dict(orient="records"),
        "gse202051_epi_endo_coupling_top": coup_df.head(5).to_dict(orient="records"),
        "st004767_human_plasma": {
            "median_qc_cv": plasma_qc_medians,
            "pdac_vs_ctrl_fdr05": int((plasma_df[plasma_df["comparison"] == "PDAC_vs_Control"]["fdr_q_value"] < 0.05).sum()),
            "pdac_vs_cp_fdr05": int((plasma_df[plasma_df["comparison"] == "PDAC_vs_ChronicPancreatitis"]["fdr_q_value"] < 0.05).sum()),
            "key_markers": df_pl_plot.to_dict(orient="records"),
        },
        "sullivan_tif_summary": tif_summary.to_dict(orient="records"),
        "legacy_equivalence": {"max_px_diff": max_px_diff, "max_pct_diff": max_pct_diff},
        "raw_cohort_stats": raw_cohort,
        "normalization_regimes": norm_summary_rows,
        "h2_spatial_noncircular": df_nc_sum.to_dict(orient="records"),
        "dopamine_artifact_summary": {
            "mean_dop_in_heme_pct": float(df_art["dop_in_heme_pct"].mean()),
            "mean_dop_vs_sm_jaccard": float(df_art["dop_vs_SM_jaccard"].mean()),
            "mean_naive_dop_starved": float(df_art["naive_dop_dead_starved"].mean()),
            "mean_naive_dop_unstarved": float(df_art["naive_dop_dead_unstarved"].mean()),
        },
        "direction_flips_in_any_regime": direction_flips,
        "benchmarks": {
            "cold_parse_6_s": round(float(cold_parse_6_s), 3),
            "warm_cache_6_ms": round(float(warm_cache_6_s * 1000.0), 2),
            "slider_ms_per_slice": round(float(slider_ms_per_slice), 2),
        },
        "overall_verdict": scorecard.overall_verdict,
        "pivot_recommendation": scorecard.pivot_recommendation,
        "round2_h2_scorecard": r2_summary,
    }
    (out_dir / "cs1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
