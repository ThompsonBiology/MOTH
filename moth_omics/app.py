"""MOTH-Omics: Generalizable Cross-Modal Hypothesis Testing Workbench."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from moth_omics import __version__
from moth_omics.core.chemistry import (
    ONCOLOGY_PDAC_PANEL,
    PLANT_LATICIFER_PANEL,
    SUPPORTED_ADDUCTS,
    calculate_adduct_mz,
    check_low_mass_artifact_risk,
    neutral_monoisotopic_mass,
    parse_formula,
)
from moth_omics.core.codegen import (
    build_reproducibility_bundle_bytes,
    figure_to_png_bytes,
    figure_to_svg_bytes,
    generate_manifest_json,
    generate_reproduce_script,
)
from moth_omics.core.cross_modal import (
    generate_synthetic_demo_bundle,
    plot_cross_modal_correlation_heatmap,
    plot_paired_scatter,
    plot_unpaired_concordance_quadrant,
    run_paired_cross_modal_correlation,
    run_unpaired_pathway_concordance,
)
from moth_omics.core.scoring import (
    context_item,
    differential_results_by_name,
    score_metabolite_targets_against_card,
    score_spatial_against_card,
    score_spatial_cohort_against_card,
    score_transcriptomics_against_card,
)
from moth_omics.core.design import (
    card_fingerprint,
    check_discriminability,
    design_report,
    equivalence_test,
    power_for_design,
    verify_card_fingerprint,
)
from moth_omics.core.hypothesis import (
    EvidenceItem,
    HypothesisCard,
    card_to_yaml,
    get_preset_cards,
    make_blank_card,
    summarize_scorecard,
)
from moth_omics.core.spatial_msi import (
    DEFAULT_PDAC_PARAMS,
    SpatialIonCube,
    discover_imzml_files,
    load_imzml_cube,
    metaspace_fetch_ion_cube,
    metaspace_search_datasets,
    plot_cohort_paired_comparison,
    plot_generic_spatial_panel,
    plot_mean_spectrum_qc,
    plot_pdac_5panel,
    run_cohort_spatial_stats,
    run_generic_bivariate_msi,
    run_generic_cohort_spatial_stats,
    run_pdac_spatial_slice,
)
from moth_omics.core.tabular_omics import (
    audit_annotations,
    cross_match_taxon_formulas,
    fetch_metabolomics_workbench,
    fetch_metabolomics_workbench_analysis,
    fetch_taxon_reference_compounds,
    infer_sample_metadata,
    list_excel_sheets,
    make_unique_labels,
    parse_omics_table,
    plot_clustered_heatmap,
    plot_feature_boxplots,
    plot_pca,
    plot_volcano,
    preprocess_matrix,
    run_differential_metabolites,
    run_multigroup_anova,
    run_pca,
)
from moth_omics.core.transcriptomics import (
    inspect_h5ad_metadata,
    load_h5ad_sliced,
    parse_precomputed_de_table,
    plot_gsea_heatmap,
    plot_multiomic_dotplot,
    plot_paired_dotplot,
    plot_split_violin,
    plot_umap,
    run_bulk_rnaseq_de,
    run_gsea_prerank,
    run_gsea_prerank_from_de,
    run_pseudobulk_de,
    run_two_factor_ols,
    suggest_metabolite_targets,
    test_pathway_permutation_null,
)
from moth_omics.paths import get_cache_dir, get_pdac_raw_dir

TEMPLATE_OPTIONS = [
    "CUSTOM_STUDY (Blank / My Dataset)",
    "CS1_PDAC",
    "CS2A_LACTUCA_LATICIFERS",
    "CS2B_GUAYULE_DROUGHT",
]

DEFAULT_GENERIC_TARGETS = pd.DataFrame(
    [
        {"Ion_Name": "Reference_Ion", "mz": 287.0550, "Polarity": "pos", "Role": "reference"},
        {"Ion_Name": "Target_Ion", "mz": 249.1485, "Polarity": "pos", "Role": "target"},
        {"Ion_Name": "Stress_Marker_Ion", "mz": 135.0309, "Polarity": "neg", "Role": "target"},
    ]
)


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "card": make_blank_card(),
        "template_choice": TEMPLATE_OPTIONS[0],
        "organism_context": "plant",
        "demo_loaded": False,
        "evidence_map": {},
        "figures": {},
        "figures_svg": {},
        "tables": {},
        "module_params": {},
        "extra_files": {},
        "rna_counts_raw": None,
        "rna_meta_raw": None,
        "rna_matrix_df": None,
        "rna_de_df": None,
        "rna_ols_df": None,
        "rna_adata": None,
        "rna_h5ad_path": None,
        "met_raw_df": None,
        "met_matrix_df": None,
        "met_clean_matrix_df": None,
        "met_meta_df": None,
        "met_ann_df": None,
        "met_qc_df": None,
        "met_de_df": None,
        "met_ols_df": None,
        "met_anova_df": None,
        "met_lotus_df": None,
        "msi_cubes": {},
        "msi_results": [],
        "msi_cohort_df": None,
        "msi_discovered_df": None,
        "msi_targets_df": DEFAULT_GENERIC_TARGETS.copy(),
        "cm_corr_df": None,
        "cm_conc_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _show_and_store_fig(
    fig: plt.Figure,
    store_name: str,
    caption: Optional[str] = None,
    dpi: int = 300,
    store_svg: bool = False,
) -> None:
    """Render Matplotlib figure in Streamlit, cache PNG (and optional SVG) bytes, and close cleanly."""
    png_bytes = figure_to_png_bytes(fig, dpi=dpi)
    st.session_state["figures"][store_name] = png_bytes
    if store_svg:
        st.session_state["figures_svg"][store_name] = figure_to_svg_bytes(fig)
    st.pyplot(fig, use_container_width=True)
    if caption:
        st.caption(caption)
    plt.close(fig)



def _spatial_power_warnings(cohort_df: "pd.DataFrame") -> list:
    """Surface block-permutation power diagnostics to the user.

    spatial_block_permutation_test sizes its blocks from the measured spatial
    autocorrelation and flags a run as underpowered when too few blocks remain
    for the permutation distribution to be meaningful. Without this the warning
    exists only in the returned dict and the user sees a bare p-value.
    """
    msgs = []
    if "BlockPerm_Underpowered" not in cohort_df.columns:
        return msgs
    flagged = cohort_df[cohort_df["BlockPerm_Underpowered"].astype(bool)]
    for _, row in flagged.iterrows():
        msgs.append(
            f"Block permutation is underpowered: {int(row.get('BlockPerm_NBlocks', 0))} "
            f"blocks at block size {int(row.get('BlockPerm_BlockSize', 0))} px. "
            "The p-value is reported but should not be treated as decisive; "
            "a larger field of view or a less autocorrelated ion is needed."
        )
    for m in msgs:
        st.warning(m)
    if "BlockPerm_BlockSizeAuto" in cohort_df.columns and bool(
        cohort_df["BlockPerm_BlockSizeAuto"].any()
    ):
        sizes = sorted({int(v) for v in cohort_df.get("BlockPerm_BlockSize", [])})
        st.caption(
            "Block size chosen automatically from measured spatial autocorrelation: "
            + ", ".join(f"{v} px" for v in sizes)
        )
    return msgs


def _upsert_evidence(key: str, item: EvidenceItem) -> None:
    st.session_state["evidence_map"][key] = item


def _load_table_from_bytes(
    raw_bytes: bytes,
    filename: str,
    sheet_name: str | int = 0,
    header_row: int = 0,
) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    bio = io.BytesIO(raw_bytes)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(bio, sheet_name=sheet_name, header=header_row)
    if suffix == ".tsv":
        return pd.read_csv(bio, sep="\t", header=header_row)
    return pd.read_csv(bio, header=header_row)


def _normalize_de_for_volcano(de_df: pd.DataFrame) -> pd.DataFrame:
    """Adapt RNA or Metabolomics DE tables to shared plot_volcano column schema."""
    vol = de_df.copy()
    if "feature" not in vol.columns:
        for cand in ("gene", "gene_symbol", "Compound_name", "name"):
            if cand in vol.columns:
                vol["feature"] = vol[cand].astype(str)
                break
        if "feature" not in vol.columns:
            vol["feature"] = vol.index.astype(str)
    if "fdr_q_value" not in vol.columns:
        for cand in ("padj", "FDR", "q_value", "qval", "pvalue"):
            if cand in vol.columns:
                vol["fdr_q_value"] = pd.to_numeric(vol[cand], errors="coerce").fillna(1.0)
                break
    if "log2fc" not in vol.columns:
        for cand in ("log2FoldChange", "logFC", "lfc", "slope"):
            if cand in vol.columns:
                vol["log2fc"] = pd.to_numeric(vol[cand], errors="coerce").fillna(0.0)
                break
    fdr_vals = np.clip(pd.to_numeric(vol["fdr_q_value"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64), 1e-300, 1.0)
    vol["fdr_q_value"] = fdr_vals
    vol["neg_log10_fdr"] = -np.log10(fdr_vals)
    return vol


_SCORECARD_COLUMNS = [
    "modality", "test_name", "statistic_summary", "p_value", "fdr_q_value",
    "effect_size", "effect_unit", "direction_matches_h1", "verdict", "warnings",
]


def _show_scorecard_table(items) -> None:
    """Show scorecard items with each effect beside its unit, every row visible.

    effect_unit used to land after warnings, at the
    far right, where it was easy to miss; a number without its unit cannot be
    read. The height fits every row so none is hidden behind a scrollbar.
    """
    df = pd.DataFrame([e.__dict__ for e in items])
    df = df[[c for c in _SCORECARD_COLUMNS if c in df.columns] +
            [c for c in df.columns if c not in _SCORECARD_COLUMNS]]
    st.dataframe(df, use_container_width=True, height=36 * (len(df) + 1) + 4)


def _card_replaced() -> None:
    """Record that a different card is now active.

    Streamlit keeps a keyed widget's own value across reruns and ignores the
    value= it is later given, so the Start tab's text boxes kept showing the
    first card they rendered. After loading the demo or switching template they
    showed the old card's title and hypotheses, and "Save Hypothesis Charter"
    would have written that stale text over the new card. The Start tab compares
    this version with the one its boxes were filled from and refills them.
    """
    st.session_state["card_version"] = st.session_state.get("card_version", 0) + 1


def _on_template_change() -> None:
    choice = st.session_state["template_choice"]
    if choice.startswith("CUSTOM_STUDY"):
        st.session_state["card"] = make_blank_card()
    else:
        presets = get_preset_cards()
        st.session_state["card"] = presets[choice]
        if choice == "CS1_PDAC":
            st.session_state["organism_context"] = "mammalian"
        else:
            st.session_state["organism_context"] = "plant"
    _card_replaced()


def _load_demo_bundle_into_state() -> None:
    """Populate all 6 tabs in 1 click using the built-in synthetic multi-omic dataset."""
    demo = generate_synthetic_demo_bundle(seed=42)
    rna_counts_df: pd.DataFrame = demo["rna_counts_df"]
    met_vendor_df: pd.DataFrame = demo["met_vendor_df"]
    meta_df: pd.DataFrame = demo["metadata_df"]
    msi_cube: SpatialIonCube = demo["msi_cube"]

    demo_card = HypothesisCard(
        id="CUSTOM_STUDY",
        title="Demo Multi-Omic Investigation: Stress Response & QC Trap Detection",
        domain="Botanical / Cross-Modal Demo",
        h1_statement=(
            "H1: Treatment shifts Glycolysis up (lactate accumulating, glucose "
            "depleting), MVA/Terpenoids down (parthenolide depleting), and "
            "Phenylpropanoids up (kaempferol accumulating), across linked "
            "RNA-seq, LC-MS, and MALDI-MSI layers."
        ),
        h0_or_h2_statement=(
            "H2: The shifts are a genotype effect plus xenobiotic contamination, "
            "not a treatment response. Glycolytic markers still rise, but "
            "phenylpropanoids fall under treatment and track genotype instead, "
            "and the apparent signal includes false drug and mammalian bile-acid "
            "annotations (Lenalidomide, Fluticasone, Taurocholic acid)."
        ),
        null_models=[
            "H0a: Unverified MS2 or >5 ppm mass-error features",
            "H0b: Non-native drug or mammalian bile-acid annotations in plant extract",
        ],
        target_compartments=["Core Reference Zone", "Outer Target Compartment"],
        condition_groups=["Control", "Treated"],
        marker_genes={
            "Glycolysis": ["HK2", "PFKM", "ALDOA", "GAPDH", "PKM", "LDHA"],
            "MVA_Terpenoid": ["HMGCR", "HMGS", "MVK", "FDPS", "GPPS", "SQLE", "CAS1"],
            "Phenylpropanoid": ["PAL1", "C4H", "4CL", "CHS", "CHI", "F3H", "FLS"],
        },
        # Every direction below is transcribed from
        # H1 above. Two of them the synthetic data bears out and one it does not,
        # on purpose: see `notes`.
        predicted_directions={
            "Glycolysis": "up",
            "MVA_Terpenoid": "down",
            "Phenylpropanoid": "up",
            # Metabolite targets use the same mapping, keyed by compound name.
            "Lactate": "up",
            "Glucose": "down",
            "Parthenolide": "down",
            "Kaempferol": "up",
            # Module 2's demo tests whether the
            # target ion is enriched in the target compartment. That was a
            # "ratio > 1.2" typed into app.py; it is now declared here.
            "Target_Ion": "up",
        },
        # H2's own predictions, so the
        # design-stage discriminability check has something to compare against.
        # H2 agrees with H1 that glycolytic markers rise, which makes that set
        # unable to tell the two apart however the statistics come out, and
        # disagrees on phenylpropanoids, which makes those decisive.
        h2_marker_genes={
            "Glycolysis": ["HK2", "PFKM", "ALDOA", "GAPDH", "PKM", "LDHA"],
            "Phenylpropanoid": ["PAL1", "C4H", "4CL", "CHS", "CHI", "F3H", "FLS"],
        },
        h2_predicted_directions={"Glycolysis": "up", "Phenylpropanoid": "down"},
        negative_control_genes=["HOUSEKEEP_01", "HOUSEKEEP_02"],
        # These were Reference_Ion, Target_Ion and
        # Stress_Marker_Ion, which are MALDI ion labels from Module 2's cube and
        # appear nowhere in the LC-MS table. Module 3 therefore reported all
        # three as never measured, and the module contributed nothing. They are
        # replaced by the compounds the synthetic LC-MS table actually contains.
        # Module 2 is unaffected: it takes its ion names directly, not from here.
        metabolite_targets=[
            {"name": "Lactate", "mz": 89.0244, "polarity": "neg", "role": "Glycolytic end product"},
            {"name": "Glucose", "mz": 179.0561, "polarity": "neg", "role": "Glycolytic substrate"},
            {"name": "Parthenolide", "mz": 249.1485, "polarity": "pos", "role": "Sesquiterpene lactone"},
            {"name": "Kaempferol", "mz": 287.0550, "polarity": "pos", "role": "Phenylpropanoid flavonol"},  # [M+H]+ of C15H10O6
        ],
        exclusion_markers=[],
        gating_thresholds={"fdr_alpha": 0.05, "max_ppm": 5.0, "mzcloud_min": 70.0},
        notes=(
            "Generated in-memory via cross_modal.generate_synthetic_demo_bundle(seed=42). "
            "The generator's ground truth is glycolysis up with treatment "
            "(+1.6), MVA down (-1.5), and phenylpropanoid driven by genotype "
            "(+1.2) while treatment suppresses it (-0.6). H1's phenylpropanoid "
            "arm therefore predicts the wrong direction, and the demo is built "
            "that way deliberately: a tool whose point is symmetric "
            "adjudication should be seen refuting a prediction, not only "
            "confirming one. Supported, Refuted and Inconclusive all appear in "
            "the demo scorecard, each with its reason."
        ),
    )
    st.session_state["card"] = demo_card
    _card_replaced()
    st.session_state["template_choice"] = TEMPLATE_OPTIONS[0]
    st.session_state["organism_context"] = "plant"
    st.session_state["demo_loaded"] = True
    st.session_state["evidence_map"] = {}
    st.session_state["tables"] = {}
    st.session_state["figures"] = {}

    # 1. Transcriptomics baseline
    de_rna, log_expr = run_bulk_rnaseq_de(rna_counts_df, meta_df, group_col="Condition", group_a="Treated", group_b="Control")
    ols_rna = run_two_factor_ols(log_expr, meta_df, "Condition", "Treated", "Genotype", "Mutant")
    rna_matrix_df = log_expr.T
    st.session_state["rna_counts_raw"] = rna_counts_df
    st.session_state["rna_meta_raw"] = meta_df
    st.session_state["rna_matrix_df"] = rna_matrix_df
    st.session_state["rna_de_df"] = de_rna
    st.session_state["rna_ols_df"] = ols_rna
    st.session_state["tables"]["module1_bulk_de"] = de_rna
    st.session_state["tables"]["module1_two_factor_ols"] = ols_rna

    sig_r = int((de_rna["fdr_q_value"] < 0.05).sum())
    # Scored on the card's declared marker sets with
    # the correlation-adjusted permutation null and a signed effect, rather than
    # on whole-transcriptome counts. The DEG count is kept below as labelled
    # context so nothing is lost from the export.
    _treated = [c for c in log_expr.columns if str(meta_df.loc[c, "Condition"]) == "Treated"]
    _control = [c for c in log_expr.columns if str(meta_df.loc[c, "Condition"]) == "Control"]
    for _ev in score_transcriptomics_against_card(
        demo_card,
        log_expr,
        group_a_cols=_treated,
        group_b_cols=_control,
        n_perm=500,
        whole_set_summary=f"{sig_r} DEGs with FDR < 0.05 across {len(de_rna)} genes",
    ):
        # One key per declared marker set so several can coexist: evidence_map is
        # keyed, and a bare "module1" would let each item overwrite the last.
        _upsert_evidence(f"module1::{_ev.test_name}", _ev)

    # 2. GC/LC-MS baseline + QC audit
    met_mat, _, met_ann = parse_omics_table(met_vendor_df, orientation="features_as_rows")
    qc_df = audit_annotations(met_ann, organism_context="plant", assay_type="lcms")
    pass_cols = [c for c in met_mat.columns if str(qc_df.loc[c, "qc_status"]).startswith("Pass")]
    clean_mat = met_mat[pass_cols] if pass_cols else met_mat
    diff_met = run_differential_metabolites(clean_mat, meta_df, group_col="Condition", group_a="Treated", group_b="Control")
    log_met = preprocess_matrix(clean_mat, impute="half_min", log2=True, scaling="none")
    ols_met = run_two_factor_ols(log_met.T, meta_df, "Condition", "Treated", "Genotype", "Mutant")

    st.session_state["met_raw_df"] = met_vendor_df
    st.session_state["met_matrix_df"] = met_mat
    st.session_state["met_clean_matrix_df"] = clean_mat
    st.session_state["met_meta_df"] = meta_df
    st.session_state["met_ann_df"] = met_ann
    st.session_state["met_qc_df"] = qc_df
    st.session_state["met_de_df"] = diff_met
    st.session_state["met_ols_df"] = ols_met
    st.session_state["tables"]["module3_qc_audit"] = pd.concat([met_ann, qc_df], axis=1)
    st.session_state["tables"]["module3_differential_features"] = diff_met
    st.session_state["tables"]["module3_two_factor_ols"] = ols_met

    sig_m = int((diff_met["fdr_q_value"] < 0.05).sum()) if not diff_met.empty else 0
    # Was one EvidenceItem carrying the whole
    # matrix's smallest p and largest |effect|, adjudicated as though it tested
    # H1. It did not: the most extreme feature anywhere in the matrix is a scan
    # statistic, not a test of a declared target. Now each declared metabolite
    # target is scored on its own, with its sign kept, and the whole-matrix
    # count is retained as labelled context that cannot move the scorecard.
    _demo_met_names = [
        str(t.get("name") or t.get("compound") or t.get("mz") or "unnamed")
        for t in (st.session_state["card"].metabolite_targets or [])
    ]
    for _ev in score_metabolite_targets_against_card(
        st.session_state["card"],
        differential_results_by_name(diff_met, _demo_met_names),
        # No whole_set_summary here: the app adds
        # its own labelled context row below, and passing both listed one
        # finding twice in the scorecard.
    ):
        _upsert_evidence(f"module3::{_ev.test_name}", _ev)
    _upsert_evidence(
        "module3::context",
        context_item(
            "GC/LC-MS Metabolomics",
            f"{sig_m} QC-passed features with FDR < 0.05 "
            f"({int((~qc_df['qc_status'].str.startswith('Pass')).sum())} traps flagged)",
            "Descriptive only. A count of significant features across the whole "
            "matrix is not a test of H1, which names specific metabolite targets.",
        ),
    )

    # 3. Spatial MSI demo cube
    sp_res = run_generic_bivariate_msi(
        msi_cube,
        target_ion_names=["Target_Ion"],
        ref_ion_names=["Reference_Ion"],
        x_gate=0.5,
        y_gate=0.5,
        normalization="tic",
    )
    st.session_state["msi_cubes"] = {msi_cube.sample_id: msi_cube}
    st.session_state["msi_results"] = [sp_res]
    st.session_state["msi_cohort_df"] = pd.DataFrame([sp_res["stats"]])
    st.session_state["msi_targets_df"] = DEFAULT_GENERIC_TARGETS.copy()
    st.session_state["tables"]["module2_generic_spatial_stats"] = st.session_state["msi_cohort_df"]
    _spatial_power_warnings(st.session_state["msi_cohort_df"])
    # Was scored with direction "ratio > 1.2" and
    # an effect of ratio / 5.0, both typed in here. Now scored like every other
    # spatial result: signed log2 enrichment, block-permutation p, direction
    # from the card.
    _upsert_evidence(
        "module2",
        score_spatial_against_card(demo_card, sp_res["stats"], "Target_Ion")[0],
    )

    # 4. Cross-modal paired & unpaired
    corr_df = run_paired_cross_modal_correlation(rna_matrix_df, log_met, method="spearman", top_rna=25, top_met=25)
    conc_df = run_unpaired_pathway_concordance(de_rna, diff_met)
    st.session_state["cm_corr_df"] = corr_df
    st.session_state["cm_conc_df"] = conc_df
    st.session_state["tables"]["module5_cross_modal_correlation"] = corr_df
    st.session_state["tables"]["module5_pathway_concordance"] = conc_df

    sig_cm = int((corr_df["fdr"] < 0.05).sum()) if not corr_df.empty else 0
    # Cross-modal correlation is retained as
    # context rather than scored. `abs_r` is unsigned by construction, so there
    # is no direction to compare against H1, and the card declares no predicted
    # correlation sign for any RNA/metabolite pair. Adjudicating the largest
    # |r| in the matrix would let an arbitrary strong pair decide the verdict.
    _upsert_evidence(
        "module5::context",
        context_item(
            "Cross-Modal Correlation",
            f"{sig_cm} pairs with FDR < 0.05"
            + (f" (max |r| = {corr_df['abs_r'].max():.2f})" if not corr_df.empty else ""),
            "Descriptive only. The correlation magnitude is unsigned and the card "
            "declares no predicted sign for any RNA/metabolite pair, so this "
            "cannot test H1. Declare predicted pair directions to make it a test.",
        ),
    )

    # Store reproducible input CSV bytes + module_params
    st.session_state["extra_files"] = {
        "inputs/demo_rna_counts.csv": rna_counts_df.to_csv(index=True).encode("utf-8"),
        "inputs/demo_metadata.csv": meta_df.to_csv(index=True).encode("utf-8"),
        "inputs/demo_met_vendor.csv": met_vendor_df.to_csv(index=False).encode("utf-8"),
        "inputs/paired_rna_matrix.csv": rna_matrix_df.to_csv(index=True).encode("utf-8"),
        "inputs/paired_met_matrix.csv": log_met.to_csv(index=True).encode("utf-8"),
        "inputs/rna_de.csv": de_rna.to_csv(index=False).encode("utf-8"),
        "inputs/met_de.csv": diff_met.to_csv(index=False).encode("utf-8"),
    }
    st.session_state["module_params"] = {
        "module1_transcriptomics": {
            "source_type": "bulk_table",
            "path": "inputs/demo_rna_counts.csv",
            "meta_path": "inputs/demo_metadata.csv",
            "group_col": "Condition",
            "group_a": "Treated",
            "group_b": "Control",
            "min_cpm": 1.0,
            "already_normalized": False,
            "two_factor": {
                "factor_a_col": "Condition",
                "factor_a_pos": "Treated",
                "factor_b_col": "Genotype",
                "factor_b_pos": "Mutant",
            },
        },
        "module3_tabular_omics": {
            "source_type": "local_table",
            "path": "inputs/demo_met_vendor.csv",
            "meta_path": "inputs/demo_metadata.csv",
            "orientation": "features_as_rows",
            "organism_context": "plant",
            "assay_type": "lcms",
            "run_qc": True,
            "filter_qc_pass": True,
            "group_col": "Condition",
            "group_a": "Treated",
            "group_b": "Control",
            "impute": "half_min",
            "log2": True,
            "scaling": "pareto",
        },
        "module5_cross_modal": {
            "mode": "paired",
            "method": "spearman",
            "rna_matrix_path": "inputs/paired_rna_matrix.csv",
            "met_matrix_path": "inputs/paired_met_matrix.csv",
            "top_rna": 25,
            "top_met": 25,
        },
    }


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("MOTH Workbench")
        st.caption("Multi-Omics Hypothesis Testing")

        st.selectbox(
            "Study Template",
            TEMPLATE_OPTIONS,
            key="template_choice",
            on_change=_on_template_change,
            help="Start from a blank custom workflow or inspect one of the benchmark case study templates.",
        )

        st.button(
            "Load Built-in Demo Dataset",
            key="btn_load_demo",
            type="primary",
            use_container_width=True,
            on_click=_load_demo_bundle_into_state,
            help="Loads paired RNA-seq counts (80 genes x 12 samples), vendor LC-MS with 4 planted QC traps, and a MALDI-MSI slice in 1 click.",
        )

        st.selectbox(
            "Organism / QC Context",
            ["plant", "mammalian", "microbe", "general"],
            key="organism_context",
            help="Controls organism-specific annotation QC checks (e.g. flagging mammalian bile acids or HMDB-only mismatch in plant/microbe extracts).",
        )

        st.divider()
        st.subheader("Session Readiness")
        rna_ok = st.session_state["rna_de_df"] is not None or st.session_state["rna_adata"] is not None
        msi_ok = len(st.session_state["msi_results"]) > 0
        ms_ok = st.session_state["met_matrix_df"] is not None
        cm_ok = st.session_state["cm_corr_df"] is not None or st.session_state["cm_conc_df"] is not None
        st.write(f"- Transcriptomics: {'✅ Ready' if rna_ok else '⚪ Not loaded'}")
        st.write(f"- Spatial MALDI-MSI: {'✅ Ready' if msi_ok else '⚪ Not loaded'}")
        st.write(f"- GC-MS / LC-MS: {'✅ Ready' if ms_ok else '⚪ Not loaded'}")
        st.write(f"- Cross-Modal: {'✅ Ready' if cm_ok else '⚪ Not loaded'}")
        st.write(f"- Evidence Items: **{len(st.session_state['evidence_map'])}**")


def _render_design_stage_panel(card: HypothesisCard) -> None:
    """Pre-data checks, surfaced in the interface.

    These run on the Hypothesis Card alone. None of them touches the data, which
    is the point: a design that cannot discriminate H1 from H2, or that has no
    power to detect the effect the card itself declares, is worth discovering
    before the analysis rather than after it.
    """
    st.divider()
    st.subheader("Design-Stage Checks")
    st.caption(
        "Run on the Hypothesis Card alone, before any data is examined. "
        "Nothing here reads the uploaded files."
    )

    thresholds = card.gating_thresholds or {}
    min_effect = float(thresholds.get("min_effect_cohens_d",
                       thresholds.get("min_effect", thresholds.get("min_abs_effect", 0.2))))
    alpha = float(thresholds.get("alpha", thresholds.get("fdr_alpha", 0.05)))

    c_pow, c_disc = st.columns([1.0, 1.3])

    with c_pow:
        st.markdown("**Power for this design**")
        n_per = int(st.number_input(
            "Samples per group", min_value=2, max_value=1000, value=6, step=1,
            key="dsg_n_per_group",
            help="Replicates per condition. For the paper's own case studies this is 3 to 6.",
        ))
        n_tests = int(st.number_input(
            "Tests to be run", min_value=1, max_value=10000,
            value=max(1, len(card.marker_genes) or 1), step=1,
            key="dsg_n_tests",
            help="Multiplicity correction. One per marker set per contrast.",
        ))
        pw = power_for_design(n_per, min_effect, alpha=alpha, n_tests=n_tests)
        power_pct = (pw.get("power") or 0.0) * 100.0
        st.metric(
            f"Power at d = {min_effect:.2f}",
            f"{power_pct:.1f}%",
            help="Probability of detecting an effect of the size this card declares.",
        )
        need = pw.get("n_per_group_for_80pct")
        if need:
            st.caption(f"80% power would need n = {need} per group.")
        for w in pw.get("warnings", []):
            st.warning(w)

    with c_disc:
        st.markdown("**Can this card discriminate H1 from H2?**")
        disc = check_discriminability(card)
        if disc.get("checked"):
            frac = disc.get("fraction_discriminating")
            st.metric(
                "Markers that separate H1 from H2",
                f"{len(disc.get('discriminating', []))} of "
                f"{len(disc.get('discriminating', [])) + len(disc.get('non_discriminating', []))}"
                + (f"  ({frac:.0%})" if frac is not None else ""),
            )
            if disc.get("decisive"):
                st.success("Decisive markers: " + ", ".join(map(str, disc["decisive"][:8])))
            if disc.get("non_discriminating"):
                st.info(
                    "Predicted the same way by both hypotheses, so uninformative: "
                    + ", ".join(map(str, disc["non_discriminating"][:8]))
                )
        else:
            st.info(
                "Not checkable yet. H2 declares no marker genes, so no marker can be "
                "tested for whether it separates the two hypotheses."
            )
        for w in disc.get("warnings", []):
            st.warning(w)

    st.markdown("**Declaration fingerprint**")
    fp = card_fingerprint(card)
    st.code(fp["digest"], language=None)
    st.caption(
        f"SHA-256 over {len(fp['fields_hashed'])} predictive fields "
        f"({', '.join(fp['fields_hashed'][:4])}, ...). {fp['note']}"
    )
    with st.expander("Verify a previously deposited digest", expanded=False):
        expected = st.text_input(
            "Deposited digest", value="", key="dsg_expected_digest",
            placeholder="paste the 64-character digest recorded before the data was examined",
        )
        if expected.strip():
            res = verify_card_fingerprint(card, expected.strip())
            if res.get("matches"):
                st.success("Matches. The predictive fields are unchanged since that deposit.")
            else:
                st.error(
                    "Does not match. A predictive field has changed since that digest "
                    "was recorded, so this card is no longer the one that was deposited."
                )


def _render_equivalence_panel(card: HypothesisCard) -> None:
    """Distinguish no effect from no power.

    An Inconclusive verdict can mean either. TOST answers which, and needs the
    group data, so it lives after the modules have run rather than beside the
    design checks.
    """
    mat = st.session_state.get("rna_matrix_df")
    meta = st.session_state.get("rna_meta_raw")
    if mat is None or meta is None or not card.marker_genes:
        st.caption(
            "Equivalence testing becomes available once Module 1 has data and the "
            "card declares at least one marker set."
        )
        return

    group_col = next(
        (c for c in ("condition", "group", "treatment") if c in meta.columns),
        meta.columns[0] if len(meta.columns) else None,
    )
    if group_col is None:
        st.caption("No grouping column found in the Module 1 metadata.")
        return

    levels = [str(x) for x in pd.unique(meta[group_col].dropna())]
    if len(levels) < 2:
        st.caption(f"Column '{group_col}' has fewer than two levels, so there is nothing to compare.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        set_name = st.selectbox("Marker set", sorted(card.marker_genes), key="eq_set")
    with c2:
        a_lvl = st.selectbox("Group A", levels, index=0, key="eq_a")
    with c3:
        b_lvl = st.selectbox("Group B", levels, index=min(1, len(levels) - 1), key="eq_b")
    with c4:
        bound = float(st.number_input(
            "Equivalence bound", min_value=0.01, max_value=5.0, value=0.50, step=0.05,
            key="eq_bound",
            help="The largest difference you would still call biologically negligible.",
        ))

    if a_lvl == b_lvl:
        st.caption("Pick two different groups.")
        return

    # Module 1 stores its matrix samples x genes;
    # this panel needs genes in the rows. It used to look for genes among the
    # sample names, find none, and report every set as missing its genes even
    # when the scorecard had tested all of them.
    declared = {str(g) for genes_ in card.marker_genes.values() for g in genes_}
    if len(declared & set(map(str, mat.columns))) > len(declared & set(map(str, mat.index))):
        mat = mat.T
    genes = [g for g in card.marker_genes.get(set_name, []) if g in mat.index]
    if len(genes) < 2:
        st.caption(f"'{set_name}' has fewer than two of its genes present in the loaded matrix.")
        return

    sub = mat.loc[genes]
    a_cols = [c for c in sub.columns if str(meta.loc[c, group_col]) == a_lvl] if group_col in meta.columns else []
    b_cols = [c for c in sub.columns if str(meta.loc[c, group_col]) == b_lvl] if group_col in meta.columns else []
    if len(a_cols) < 2 or len(b_cols) < 2:
        st.caption("Each group needs at least two samples present in the matrix.")
        return

    a_vals = sub[a_cols].mean(axis=0).to_numpy(dtype=float)
    b_vals = sub[b_cols].mean(axis=0).to_numpy(dtype=float)
    res = equivalence_test(a_vals, b_vals, bound)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Verdict", str(res.get("verdict", "n/a")))
    with m2:
        st.metric("TOST p (equivalence)", f"{float(res['p_tost']):.4g}" if res.get("p_tost") is not None else "n/a")
    with m3:
        st.metric("p (difference)", f"{float(res['p_difference']):.4g}" if res.get("p_difference") is not None else "n/a")

    ci = res.get("ci")
    st.caption(
        f"Observed difference {float(res['difference']):+.3f}"
        + (f", {100 * float(res.get('ci_level', 0.90)):.0f}% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")
        + f", equivalence bound \u00b1{float(res.get('bound', bound)):.2f}"
        + (f", df = {float(res['df']):.1f}" if res.get("df") is not None else "")
    )

    verdict = str(res.get("verdict", ""))
    note = str(res.get("note", "")).strip()
    if verdict == "Equivalent":
        st.success(note or "The difference falls inside the declared bound: evidence of absence.")
    elif verdict == "Different":
        st.warning(note or "The difference exceeds the declared bound.")
    else:
        st.info(note or "Neither equivalent nor different: the design cannot place the difference.")


def _render_tab1_hypothesis() -> None:
    st.header("1. Start & Hypothesis Charter")
    st.info(
        "**How MOTH works in 3 steps:** "
        "**(1)** Upload your own RNA-seq, MALDI-MSI `.imzML`, or GC/LC-MS table in Tabs 2–4 — or click **Load Built-in Demo Dataset** in the sidebar. "
        "**(2)** Audit MS annotations against mass accuracy, MS2/RI verification, synthetic INN drug stems, and organism database traps, then compare Transcriptomics vs. Metabolomics in **Tab 5**. "
        "**(3)** Export a self-contained JSON manifest, runnable `reproduce_analysis.py`, figures, and CSVs in **Tab 6**."
    )

    if st.session_state["demo_loaded"]:
        st.success("Built-in Demo Dataset is active across all 6 tabs. You can replace any modality with your own files at any time.")

    card: HypothesisCard = st.session_state["card"]
    col1, col2 = st.columns([1.2, 1.0])

    with col1:
        st.subheader("Pre-Registered Hypothesis Definition")
        if st.session_state.get("_card_widgets_version") != st.session_state.get("card_version", 0):
            st.session_state["h_title"] = card.title
            st.session_state["h_domain"] = card.domain
            st.session_state["h_h1"] = card.h1_statement
            st.session_state["h_h0"] = card.h0_or_h2_statement
            st.session_state["h_notes"] = card.notes
            st.session_state["_card_widgets_version"] = st.session_state.get("card_version", 0)
        title_val = st.text_input("Study Title", key="h_title")
        domain_val = st.text_input("Domain / Organism", key="h_domain")
        h1_val = st.text_area("Primary Hypothesis (H1)", height=90, key="h_h1")
        h0_val = st.text_area("Competing / Null Hypothesis (H0 / H2)", height=90, key="h_h0")
        notes_val = st.text_area("Notes / Dataset Provenance", height=70, key="h_notes")

        if st.button("Save Hypothesis Charter", key="btn_save_card"):
            card.title = title_val
            card.domain = domain_val
            card.h1_statement = h1_val
            card.h0_or_h2_statement = h0_val
            card.notes = notes_val
            st.session_state["card"] = card
            st.success("Hypothesis charter updated.")

    with col2:
        st.subheader("Exact-Mass Formula & Adduct Checker")
        st.caption("Compute theoretical monoisotopic m/z and screen <500 Da MALDI matrix artifact risks.")
        c_a, c_b = st.columns(2)
        with c_a:
            formula_in = st.text_input("Neutral Formula", value="C15H20O3", key="chem_formula")
        with c_b:
            adduct_in = st.selectbox("Adduct", SUPPORTED_ADDUCTS, index=0, key="chem_adduct")

        try:
            parsed = parse_formula(formula_in)
            neutral_m = neutral_monoisotopic_mass(formula_in)
            adduct_mz = calculate_adduct_mz(formula_in, adduct_in)
            risks = check_low_mass_artifact_risk(adduct_mz, name=formula_in)
            st.metric(f"Theoretical {adduct_in} m/z", f"{adduct_mz:.4f}", delta=f"Neutral: {neutral_m:.4f} Da")
            st.caption(f"Elements: {parsed}")
            if risks:
                for rw in risks:
                    st.warning(rw)
        except Exception as exc:
            st.error(f"Formula parse error: {exc}")

        with st.expander("Reference Target Panels (Oncology / Plant)", expanded=False):
            st.write("**PDAC Panel:**")
            st.dataframe(pd.DataFrame(ONCOLOGY_PDAC_PANEL), use_container_width=True)
            st.write("**Plant Laticifer Panel:**")
            st.dataframe(pd.DataFrame(PLANT_LATICIFER_PANEL), use_container_width=True)

    _render_design_stage_panel(card)

    st.divider()
    st.subheader("Live Cross-Modal Evidence Scorecard")
    ev_items = list(st.session_state["evidence_map"].values())
    if ev_items:
        scorecard = summarize_scorecard(st.session_state["card"], ev_items)
        st.metric("Overall Hypothesis Verdict", scorecard.overall_verdict)
        # Show the scorecard's items, which carry the
        # multiplicity-corrected q and verdict, not the raw ones they came from.
        ev_items = scorecard.items
        _show_scorecard_table(ev_items)
        st.caption(
            "fdr_q_value is corrected across every test of H1 on this scorecard "
            "(Benjamini-Hochberg), and the verdict rests on it. effect_size is in "
            "effect_unit; each unit has its own size threshold."
        )
        n_inconclusive = sum(1 for e in ev_items if e.verdict == "Inconclusive")
        if n_inconclusive:
            st.info(
                f"{n_inconclusive} of {len(ev_items)} items are Inconclusive. That can mean "
                "no effect, or no power to see one. The equivalence test below separates "
                "the two."
            )
    else:
        st.caption("Run any analysis in Tabs 2–5 (or click Load Built-in Demo Dataset) to populate the scorecard.")

    with st.expander("Equivalence test (TOST) — is this a real null, or an underpowered one?", expanded=False):
        _render_equivalence_panel(card)


def _render_bulk_dotplot_studio(key_prefix: str = "bulk_dp") -> None:
    """Render Derek's signature black-edged RdYlBu_r DotPlot on Bulk RNA-seq matrices."""
    rna_mat: Optional[pd.DataFrame] = st.session_state.get("rna_matrix_df")
    rna_de: Optional[pd.DataFrame] = st.session_state.get("rna_de_df")
    meta_df: Optional[pd.DataFrame] = st.session_state.get("rna_meta_raw")
    if rna_mat is None or meta_df is None or rna_mat.empty:
        return

    with st.expander("Publication Dot Plot Builder (600 DPI)", expanded=True):
        card_groups = {
            k: [g for g in v if g in rna_mat.columns]
            for k, v in (st.session_state["card"].marker_genes or {}).items()
            if any(g in rna_mat.columns for g in v)
        }
        if not card_groups and rna_de is not None and not rna_de.empty:
            top_g = [g for g in rna_de["gene"].head(12).tolist() if g in rna_mat.columns]
            if top_g:
                card_groups = {"Top DEGs": top_g}
        if not card_groups:
            fallback_g = rna_mat.var(axis=0).sort_values(ascending=False).head(12).index.tolist()
            card_groups = {"Top Variable Genes": fallback_g}

        all_cols = [str(c) for c in meta_df.columns]
        c1, c2, c3 = st.columns(3)
        with c1:
            gcol = st.selectbox("Row Grouping Column", all_cols, index=0, key=f"{key_prefix}_gcol")
        with c2:
            style_sel = st.selectbox("Style Preset", ["presentation", "compact"], index=0, key=f"{key_prefix}_style")
        with c3:
            tpos_sel = st.selectbox("Title Placement", ["left_vertical", "top"], index=0, key=f"{key_prefix}_tpos")

        sel_genes = [g for gl in card_groups.values() for g in gl][:24]
        common_s = [s for s in meta_df.index if s in rna_mat.index]
        if len(common_s) < 2 or not sel_genes:
            return
        sub = rna_mat.loc[common_s, sel_genes].astype(np.float64)
        # Row-wise z-score across groups, size = % samples above median (or -log10(FDR) if DE present)
        grp_series = meta_df.loc[common_s, gcol].astype(str)
        grp_means = sub.groupby(grp_series).mean()
        z_mat = (grp_means - grp_means.mean(axis=0)) / grp_means.std(axis=0).replace(0.0, 1.0)
        z_mat = z_mat.fillna(0.0)
        size_mat = pd.DataFrame(
            np.tile(1.0, z_mat.shape),
            index=z_mat.index,
            columns=z_mat.columns,
        )
        size_label = "-log10(FDR)"
        sig_mat = None
        if rna_de is not None and "gene" in rna_de.columns and "fdr_q_value" in rna_de.columns:
            q_lut = dict(zip(rna_de["gene"].astype(str), pd.to_numeric(rna_de["fdr_q_value"], errors="coerce").fillna(1.0)))
            for g in z_mat.columns:
                qv = max(float(q_lut.get(g, 1.0)), 1e-12)
                size_mat[g] = min(-math.log10(qv), 6.0)
            sig_mat = pd.DataFrame(
                {g: ["*" if float(q_lut.get(g, 1.0)) < 0.05 else "" for _ in z_mat.index] for g in z_mat.columns},
                index=z_mat.index,
            )
        else:
            size_label = "% Active (>median)"
            meds = sub.median(axis=0)
            size_mat = (sub > meds).groupby(grp_series).mean() * 100.0

        fig_dp = plot_multiomic_dotplot(
            color_df=z_mat,
            size_df=size_mat,
            feature_groups=card_groups,
            sig_mask_df=sig_mat,
            cmap="RdYlBu_r",
            center=0.0,
            color_label="Scaled Mean Expr (Z)",
            size_label=size_label,
            title="Transcriptomics\nSignature DotPlot",
            title_position=tpos_sel,
            style_preset=style_sel,
            size_vmax=6.0 if size_label == "-log10(FDR)" else 100.0,
        )
        _show_and_store_fig(fig_dp, "module1_bulk_signature_dotplot", dpi=600, store_svg=True)
        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                "Download DotPlot (600 DPI PNG)",
                data=st.session_state["figures"]["module1_bulk_signature_dotplot"],
                file_name="moth_transcriptomics_dotplot_600dpi.png",
                mime="image/png",
                key=f"{key_prefix}_dl",
            )
        with dl_c2:
            st.download_button(
                "Download DotPlot (SVG)",
                data=st.session_state["figures_svg"]["module1_bulk_signature_dotplot"],
                file_name="moth_transcriptomics_dotplot.svg",
                mime="image/svg+xml",
                key=f"{key_prefix}_dl_svg",
            )


def _render_tab2_transcriptomics() -> None:
    st.header("2. Transcriptomics (Bulk RNA-seq, Pre-Computed DE, or scRNA-seq)")

    modes = [
        "Upload Counts / TPM / FPKM + Metadata (CSV/TSV/Excel)",
        "Upload Pre-Computed DE Table (DESeq2 / edgeR / limma)",
        "Single-Cell .h5ad File",
    ]
    if st.session_state["demo_loaded"]:
        modes.insert(0, "Active Demo Bulk RNA-seq")

    mode = st.radio("Transcriptomics Input Mode", modes, horizontal=True, key="rna_mode")

    if mode == "Active Demo Bulk RNA-seq" and st.session_state["rna_counts_raw"] is not None:
        counts_df = st.session_state["rna_counts_raw"]
        meta_df = st.session_state["rna_meta_raw"]
        de_df = st.session_state["rna_de_df"]
        ols_df = st.session_state["rna_ols_df"]
        st.caption(f"Demo counts: {counts_df.shape[0]} genes x {counts_df.shape[1]} samples")
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            fig_v = plot_volcano(_normalize_de_for_volcano(de_df), title="Demo Bulk RNA-seq Volcano (Treated vs Control)")
            _show_and_store_fig(fig_v, "module1_rna_volcano")
        with col_right:
            st.dataframe(de_df.head(25), use_container_width=True)
            if ols_df is not None:
                st.write("**Two-Factor Factorial OLS (`Condition + Genotype`):**")
                st.dataframe(ols_df.head(15), use_container_width=True)
        _render_bulk_dotplot_studio(key_prefix="demo_bulk_dp")
        return

    if mode == "Upload Counts / TPM / FPKM + Metadata (CSV/TSV/Excel)":
        c_up1, c_up2 = st.columns(2)
        with c_up1:
            up_counts = st.file_uploader("Expression Matrix (genes x samples)", type=["csv", "tsv", "xlsx", "xls"], key="rna_up_counts")
        with c_up2:
            up_meta = st.file_uploader("Optional Sample Metadata CSV/Excel", type=["csv", "tsv", "xlsx", "xls"], key="rna_up_meta")

        if up_counts is not None:
            raw_bytes = up_counts.getvalue()
            sheets = list_excel_sheets(raw_bytes)
            sheet = st.selectbox("Expression Worksheet", sheets, key="rna_counts_sheet") if sheets else 0
            raw_tbl = _load_table_from_bytes(raw_bytes, up_counts.name, sheet_name=sheet)
            gene_col_opts = ["(Use Index)"] + [str(c) for c in raw_tbl.columns]
            gcol_choice = st.selectbox("Gene Identifier Column", gene_col_opts, index=1 if len(gene_col_opts) > 1 and not pd.api.types.is_numeric_dtype(raw_tbl.iloc[:, 0]) else 0, key="rna_gene_col")

            if gcol_choice != "(Use Index)":
                work_counts = raw_tbl.copy()
                work_counts.index = make_unique_labels(work_counts[gcol_choice].tolist(), fallback_prefix="Gene")
                work_counts = work_counts.drop(columns=[gcol_choice])
            else:
                work_counts = raw_tbl.copy()
                work_counts.index = make_unique_labels(work_counts.index.tolist(), fallback_prefix="Gene")

            work_counts = work_counts.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")

            if up_meta is not None:
                mbytes = up_meta.getvalue()
                msheets = list_excel_sheets(mbytes)
                msheet = st.selectbox("Metadata Worksheet", msheets, key="rna_meta_sheet") if msheets else 0
                meta_raw = _load_table_from_bytes(mbytes, up_meta.name, sheet_name=msheet)
                if not pd.api.types.is_numeric_dtype(meta_raw.iloc[:, 0]):
                    meta_df = meta_raw.set_index(meta_raw.columns[0])
                else:
                    meta_df = meta_raw.copy()
                meta_df.index = meta_df.index.astype(str)
            else:
                meta_df = infer_sample_metadata(work_counts.columns.tolist())

            c_opt1, c_opt2, c_opt3 = st.columns(3)
            with c_opt1:
                already_norm = st.checkbox("Already normalized (TPM/FPKM/VST)", value=False, key="rna_already_norm")
            with c_opt2:
                already_log2 = st.checkbox("Already log2-scaled", value=False, key="rna_already_log2")
            with c_opt3:
                min_cpm = st.number_input("Min mean CPM filter", min_value=0.0, value=1.0, step=0.5, key="rna_min_cpm")

            group_cols = [str(c) for c in meta_df.columns]
            sel_gcol = st.selectbox("Grouping Column", group_cols, key="rna_group_col")
            grp_vals = sorted(meta_df[sel_gcol].astype(str).unique().tolist())
            ca, cb = st.columns(2)
            with ca:
                grp_a = st.selectbox("Group A (Target / Case)", grp_vals, index=0, key="rna_group_a")
            with cb:
                grp_b = st.selectbox("Group B (Reference / Control)", grp_vals, index=1 if len(grp_vals) > 1 else 0, key="rna_group_b")

            use_ols = st.checkbox("Also run Two-Factor OLS (Factor A + Factor B)", value=False, key="rna_use_ols")
            fa_col, fa_pos, fb_col, fb_pos = sel_gcol, grp_a, sel_gcol, grp_b
            if use_ols and len(group_cols) >= 2:
                o1, o2, o3, o4 = st.columns(4)
                with o1:
                    fa_col = st.selectbox("Factor A Column", group_cols, index=0, key="rna_ols_fa")
                with o2:
                    fa_pos = st.selectbox("Factor A Positive Level", sorted(meta_df[fa_col].astype(str).unique()), key="rna_ols_fap")
                with o3:
                    fb_col = st.selectbox("Factor B Column", group_cols, index=1, key="rna_ols_fb")
                with o4:
                    fb_pos = st.selectbox("Factor B Positive Level", sorted(meta_df[fb_col].astype(str).unique()), key="rna_ols_fbp")

            if st.button("Run Bulk RNA-seq Differential Expression", key="btn_run_bulk_rna", type="primary"):
                try:
                    de_df, log_expr = run_bulk_rnaseq_de(
                        work_counts,
                        meta_df,
                        group_col=sel_gcol,
                        group_a=grp_a,
                        group_b=grp_b,
                        min_cpm=float(min_cpm),
                        already_normalized=bool(already_norm),
                        already_log2=bool(already_log2),
                    )
                    st.session_state["rna_counts_raw"] = work_counts
                    st.session_state["rna_meta_raw"] = meta_df
                    st.session_state["rna_matrix_df"] = log_expr.T
                    st.session_state["rna_de_df"] = de_df
                    st.session_state["tables"]["module1_bulk_de"] = de_df

                    if use_ols and len(group_cols) >= 2:
                        ols_df = run_two_factor_ols(log_expr, meta_df, fa_col, fa_pos, fb_col, fb_pos)
                        st.session_state["rna_ols_df"] = ols_df
                        st.session_state["tables"]["module1_two_factor_ols"] = ols_df

                    sig_n = int((de_df["fdr_q_value"] < 0.05).sum())
                    # Was a single adjudicated item
                    # built from the whole matrix's smallest q and largest
                    # |Cohen's d|. That is the most extreme gene anywhere, not a
                    # test of the card's declared sets, and its sign was discarded.
                    # Now each declared marker set is tested with the
                    # correlation-adjusted permutation null and a signed effect,
                    # negative controls are checked, and the DEG count is kept
                    # as labelled context that cannot move the scorecard.
                    _a_cols = [str(s) for s in meta_df.index[meta_df[sel_gcol].astype(str) == str(grp_a)]]
                    _b_cols = [str(s) for s in meta_df.index[meta_df[sel_gcol].astype(str) == str(grp_b)]]
                    # run_bulk_rnaseq_de returns genes x samples, which is what
                    # the scorer wants. This line used to transpose it, so no
                    # declared gene was ever found on uploaded data.
                    _genes_by_sample = log_expr
                    for _ev in score_transcriptomics_against_card(
                        st.session_state["card"],
                        _genes_by_sample,
                        _a_cols,
                        _b_cols,
                        # No whole_set_summary here: the app adds
                        # its own labelled context row below, and passing both listed one
                        # finding twice in the scorecard.
                    ):
                        _upsert_evidence(f"module1::{_ev.test_name}", _ev)
                    _upsert_evidence(
                        "module1::context",
                        context_item(
                            "Bulk Transcriptomics",
                            f"{grp_a} vs {grp_b}: {sig_n} DEGs with FDR < 0.05",
                            "Descriptive only. A count of differentially expressed genes "
                            "across the whole transcriptome is not a test of H1, which "
                            "names specific marker sets and their predicted directions.",
                        ),
                    )
                    st.session_state["extra_files"]["inputs/rna_counts.csv"] = work_counts.to_csv(index=True).encode("utf-8")
                    st.session_state["extra_files"]["inputs/rna_metadata.csv"] = meta_df.to_csv(index=True).encode("utf-8")
                    st.session_state["extra_files"]["inputs/paired_rna_matrix.csv"] = log_expr.T.to_csv(index=True).encode("utf-8")
                    st.session_state["extra_files"]["inputs/rna_de.csv"] = de_df.to_csv(index=False).encode("utf-8")
                    st.session_state["module_params"]["module1_transcriptomics"] = {
                        "source_type": "bulk_table",
                        "path": "inputs/rna_counts.csv",
                        "meta_path": "inputs/rna_metadata.csv",
                        "group_col": sel_gcol,
                        "group_a": grp_a,
                        "group_b": grp_b,
                        "min_cpm": float(min_cpm),
                        "already_normalized": bool(already_norm),
                    }
                    st.success(f"Computed DE across {len(de_df)} genes ({sig_n} at FDR < 0.05).")
                except Exception as exc:
                    st.error(f"Bulk DE failed: {exc}")

        if st.session_state["rna_de_df"] is not None:
            de_cur = st.session_state["rna_de_df"]
            fig_v = plot_volcano(_normalize_de_for_volcano(de_cur), title="Transcriptomics Volcano Plot")
            _show_and_store_fig(fig_v, "module1_rna_volcano")
            _render_bulk_dotplot_studio(key_prefix="upload_bulk_dp")
            st.dataframe(de_cur.head(30), use_container_width=True)

            up_bulk_gmt = st.file_uploader("Optional .gmt Gene Set File for Sample-Level Genome-Wide GSEA", type=["gmt"], key="bulk_up_gmt")
            if up_bulk_gmt is not None and st.button("Run Sample-Level GSEA Prerank", key="btn_run_bulk_gsea"):
                try:
                    gmt_p = get_cache_dir(create=True) / "uploaded_h5ad" / Path(up_bulk_gmt.name).name
                    gmt_p.parent.mkdir(parents=True, exist_ok=True)
                    gmt_p.write_bytes(up_bulk_gmt.getvalue())
                    gsea_res = run_gsea_prerank_from_de(de_cur, gmt_p)
                    if not gsea_res.empty and "Term" in gsea_res.columns and "NES" in gsea_res.columns:
                        nes_mat = gsea_res.set_index("Term")[["NES"]].head(15)
                        _show_and_store_fig(plot_gsea_heatmap(nes_mat, title="Sample-Level GSEA Prerank (NES)"), "module1_gsea_heatmap")
                    st.dataframe(gsea_res.head(20), use_container_width=True)
                except Exception as exc:
                    st.error(f"Sample-level GSEA failed: {exc}")

            # Pathway permutation null & metabolite suggestions
            sig_genes = de_cur.loc[de_cur.get("fdr_q_value", de_cur.get("padj", 1.0)) < 0.05, "gene"].head(40).tolist()
            if sig_genes:
                sugg = suggest_metabolite_targets(sig_genes)
                if sugg:
                    st.write("**Suggested Downstream Metabolite Targets from Significant DEGs:**")
                    st.dataframe(pd.DataFrame(sugg), use_container_width=True)

    elif mode == "Upload Pre-Computed DE Table (DESeq2 / edgeR / limma)":
        up_de = st.file_uploader("Pre-Computed DE Table", type=["csv", "tsv", "xlsx", "xls"], key="rna_up_prede")
        if up_de is not None:
            raw_bytes = up_de.getvalue()
            sheets = list_excel_sheets(raw_bytes)
            sheet = st.selectbox("Worksheet", sheets, key="rna_prede_sheet") if sheets else 0
            raw_de = _load_table_from_bytes(raw_bytes, up_de.name, sheet_name=sheet)
            if st.button("Parse Pre-Computed DE Table", key="btn_parse_prede", type="primary"):
                try:
                    de_df = parse_precomputed_de_table(raw_de)
                    st.session_state["rna_de_df"] = de_df
                    st.session_state["tables"]["module1_precomputed_de"] = de_df
                    st.session_state["extra_files"]["inputs/rna_precomputed_de.csv"] = raw_de.to_csv(index=False).encode("utf-8")
                    st.session_state["extra_files"]["inputs/rna_de.csv"] = de_df.to_csv(index=False).encode("utf-8")
                    st.session_state["module_params"]["module1_transcriptomics"] = {
                        "source_type": "precomputed_de",
                        "path": "inputs/rna_precomputed_de.csv",
                    }
                    sig_n = int((de_df["padj"] < 0.05).sum())
                    # An imported DE table carries no
                    # expression matrix, so the correlation-adjusted set-level null
                    # cannot be computed and the declared sets cannot be tested here.
                    # Retained as context rather than adjudicated from the single
                    # most extreme row. Note the old code also halved the effect
                    # (`min(top_eff / 2.0, 2.0)`) to make a log2 fold change look
                    # like a Cohen's d, which it is not.
                    _upsert_evidence(
                        "module1::context",
                        context_item(
                            "Pre-Computed Transcriptomics",
                            f"Imported DE ({Path(up_de.name).name}): {sig_n} genes with padj < 0.05",
                            "Descriptive only. Testing the card's declared marker sets "
                            "needs the expression matrix, not a summary table: upload "
                            "counts in this tab to score H1 directly.",
                        ),
                    )
                    st.success(f"Loaded {len(de_df)} DE rows ({sig_n} at padj < 0.05).")
                except Exception as exc:
                    st.error(f"Could not parse DE table: {exc}")

        if st.session_state["rna_de_df"] is not None:
            fig_v = plot_volcano(_normalize_de_for_volcano(st.session_state["rna_de_df"]), title="Pre-Computed DE Volcano")
            _show_and_store_fig(fig_v, "module1_rna_volcano")
            st.dataframe(st.session_state["rna_de_df"].head(30), use_container_width=True)
            up_pre_gmt = st.file_uploader("Optional .gmt Gene Set File for Sample-Level GSEA", type=["gmt"], key="prede_up_gmt")
            if up_pre_gmt is not None and st.button("Run GSEA on Pre-Computed DE", key="btn_run_prede_gsea"):
                try:
                    gmt_p = get_cache_dir(create=True) / "uploaded_h5ad" / Path(up_pre_gmt.name).name
                    gmt_p.parent.mkdir(parents=True, exist_ok=True)
                    gmt_p.write_bytes(up_pre_gmt.getvalue())
                    gsea_res = run_gsea_prerank_from_de(st.session_state["rna_de_df"], gmt_p)
                    if not gsea_res.empty and "Term" in gsea_res.columns and "NES" in gsea_res.columns:
                        _show_and_store_fig(plot_gsea_heatmap(gsea_res.set_index("Term")[["NES"]].head(15)), "module1_gsea_heatmap")
                    st.dataframe(gsea_res.head(20), use_container_width=True)
                except Exception as exc:
                    st.error(f"GSEA failed: {exc}")

    else:
        st.caption("Backed inspection and targeted pseudobulk analysis for single-cell .h5ad objects.")
        up_h5 = st.file_uploader("Upload .h5ad file (or provide local path below)", type=["h5ad"], key="rna_up_h5ad")
        local_h5 = st.text_input("Or local .h5ad path", value="", key="rna_local_h5ad")
        h5_path: Optional[Path] = None
        if up_h5 is not None:
            cache_f = get_cache_dir(create=True) / "uploaded_h5ad" / Path(up_h5.name).name
            cache_f.parent.mkdir(parents=True, exist_ok=True)
            cache_f.write_bytes(up_h5.getvalue())
            h5_path = cache_f
        elif local_h5.strip():
            cand = Path(local_h5.strip())
            if cand.exists():
                h5_path = cand
            else:
                st.warning(f"Path not found: {cand}")

        if h5_path is not None:
            meta_info = inspect_h5ad_metadata(h5_path)
            st.write(f"**Cells:** {meta_info['n_obs']} | **Genes:** {meta_info['n_vars']}")
            obs_cols = meta_info.get("obs_columns", [])
            card_genes = sorted({g for gl in st.session_state["card"].marker_genes.values() for g in gl})
            default_genes = ", ".join(card_genes[:20]) if card_genes else "PDK4, SLC16A3, ULK1, TXNIP, CASP3"
            genes_str = st.text_input("Target Genes (comma-separated)", value=default_genes, key="sc_genes_str")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                grp_col = st.selectbox("Group Column", obs_cols, key="sc_grp_col")
            with c2:
                grp_a = st.text_input("Group A", value="", key="sc_grp_a")
            with c3:
                grp_b = st.text_input("Group B", value="", key="sc_grp_b")
            with c4:
                samp_col = st.selectbox("Sample / Patient Column", obs_cols, key="sc_samp_col")

            cf1, cf2 = st.columns(2)
            with cf1:
                sub_col_opts = ["(All Cells / No Filter)"] + obs_cols
                sub_col_sel = st.selectbox("Compartment Filter Column (optional)", sub_col_opts, key="sc_subset_col")
            with cf2:
                sub_val_in = st.text_input("Compartment Value (e.g. Endocrine)", value="", key="sc_subset_val")

            up_gmt = st.file_uploader("Optional .gmt Gene Set File for GSEA (Exploratory cell-level on sliced .h5ad)", type=["gmt"], key="sc_up_gmt")

            if st.button("Slice .h5ad & Run Pseudobulk DE", key="btn_run_sc_de", type="primary"):
                try:
                    t_genes = [g.strip() for g in genes_str.split(",") if g.strip()]
                    if not t_genes:
                        st.error(
                            "Enter at least one gene symbol. With an empty list every gene "
                            "in the file is loaded into a dense matrix, which needs tens of "
                            "gigabytes on an atlas-scale .h5ad and defeats the point of slicing."
                        )
                        st.stop()
                    adata, slice_stats = load_h5ad_sliced(h5_path, target_genes=t_genes)
                    st.session_state["rna_adata"] = adata
                    if grp_a and grp_b and t_genes:
                        sc_sub_col = None if sub_col_sel.startswith("(All") else sub_col_sel
                        sc_sub_val = sub_val_in.strip() or None
                        de_df, pb_mat = run_pseudobulk_de(
                            adata,
                            t_genes,
                            grp_col,
                            grp_a,
                            grp_b,
                            samp_col,
                            subset_col=sc_sub_col,
                            subset_val=sc_sub_val,
                        )
                        st.session_state["rna_de_df"] = de_df
                        st.session_state["rna_matrix_df"] = pb_mat
                        st.session_state["tables"]["module1_pseudobulk_de"] = de_df
                    st.success(f"Loaded sliced AnnData: {adata.n_obs} cells x {adata.n_vars} genes (Peak RSS: {slice_stats.get('peak_rss_mb', 0):.1f} MB).")
                except Exception as exc:
                    st.error(f"scRNA-seq slicing error: {exc}")

            if st.session_state["rna_adata"] is not None:
                adata = st.session_state["rna_adata"]
                vis_genes = [g for g in [x.strip() for x in genes_str.split(",") if x.strip()] if g in adata.var_names][:20]
                if "X_umap" in adata.obsm and grp_col in adata.obs.columns:
                    _show_and_store_fig(plot_umap(adata, color=grp_col, title=f"UMAP ({grp_col})"), "module1_umap")
                if vis_genes and grp_col in adata.obs.columns:
                    with st.expander("Publication Dot Plot Builder (600 DPI)", expanded=True):
                        dp_c1, dp_c2, dp_c3, dp_c4 = st.columns(4)
                        with dp_c1:
                            dp_mode = st.selectbox("Layout Mode", ["Standard Group", "Paired Interleaved", "Ordered Categories", "Marker-Gated Fate Split"], key="sc_dp_mode")
                        with dp_c2:
                            dp_style = st.selectbox("Style Preset", ["presentation", "compact"], key="sc_dp_style")
                        with dp_c3:
                            dp_tpos = st.selectbox("Title Placement", ["left_vertical", "top"], key="sc_dp_tpos")
                        with dp_c4:
                            dp_cmap = st.selectbox("Colormap", ["RdYlBu_r", "viridis", "coolwarm"], key="sc_dp_cmap")
                        dp_pair_col, dp_ref, dp_collapse, dp_order, dp_gate = None, None, None, None, None
                        if dp_mode == "Paired Interleaved":
                            p1, p2, p3 = st.columns(3)
                            with p1:
                                dp_pair_col = st.selectbox("Pair Column (e.g. treatment_status)", [str(c) for c in adata.obs.columns], key="sc_dp_pair_col")
                            with p2:
                                dp_ref = st.text_input("Reference Level (e.g. Untreated)", value="Untreated", key="sc_dp_ref")
                            with p3:
                                dp_collapse = st.text_input("Collapse Others To (optional)", value="Treated", key="sc_dp_collapse") or None
                        elif dp_mode == "Ordered Categories":
                            ord_txt = st.text_input("Category Order (comma-separated)", value="Untreated, RT, GART, CRT, CRTx, CRTn, CRTl, CRTln", key="sc_dp_ord")
                            dp_order = [x.strip() for x in ord_txt.split(",") if x.strip()]
                        elif dp_mode == "Marker-Gated Fate Split":
                            dp_gate = st.selectbox("Fate Gate Gene (e.g. CASP3)", vis_genes, key="sc_dp_gate")
                        dp_title = st.text_input("DotPlot Title", value=f"Marker Expression\n({grp_col})", key="sc_dp_title")
                        card_dict = {
                            k: [g for g in v if g in adata.var_names]
                            for k, v in (st.session_state["card"].marker_genes or {}).items()
                            if any(g in adata.var_names for g in v)
                        }
                        marker_payload = card_dict if card_dict else vis_genes
                        dp_fig = plot_paired_dotplot(
                            adata,
                            marker_payload,
                            groupby=grp_col,
                            cmap=dp_cmap,
                            title=dp_title,
                            pair_col=dp_pair_col,
                            ref_value=dp_ref,
                            collapse_non_ref=dp_collapse,
                            category_order=dp_order,
                            gate_gene=dp_gate,
                            style_preset=dp_style,
                            title_position=dp_tpos,
                        )
                        _show_and_store_fig(dp_fig, "module1_dotplot", dpi=600, store_svg=True)
                        dl_s1, dl_s2 = st.columns(2)
                        with dl_s1:
                            st.download_button(
                                "Download DotPlot (600 DPI PNG)",
                                data=st.session_state["figures"]["module1_dotplot"],
                                file_name="moth_scrna_dotplot_600dpi.png",
                                mime="image/png",
                                key="sc_dp_dl",
                            )
                        with dl_s2:
                            st.download_button(
                                "Download DotPlot (SVG)",
                                data=st.session_state["figures_svg"]["module1_dotplot"],
                                file_name="moth_scrna_dotplot.svg",
                                mime="image/svg+xml",
                                key="sc_dp_dl_svg",
                            )
                    _show_and_store_fig(plot_split_violin(adata, vis_genes[:6], groupby=grp_col), "module1_split_violin")
                if up_gmt is not None and grp_a and grp_b:
                    st.warning("Exploratory only: cell-level Wilcoxon GSEA on sliced .h5ad genes treats cells from the same patient as independent. For confirmatory GSEA, upload a genome-wide Bulk/Pre-computed DE table above.")
                    gmt_path = get_cache_dir(create=True) / "uploaded_h5ad" / Path(up_gmt.name).name
                    gmt_path.parent.mkdir(parents=True, exist_ok=True)
                    gmt_path.write_bytes(up_gmt.getvalue())
                    gsea_res = run_gsea_prerank(adata, groupby=grp_col, group=grp_a, reference=grp_b, gmt_path=gmt_path)
                    if not gsea_res.empty and "Term" in gsea_res.columns and "NES" in gsea_res.columns:
                        nes_mat = gsea_res.set_index("Term")[["NES"]].head(15)
                        _show_and_store_fig(plot_gsea_heatmap(nes_mat, title="Exploratory Cell-Level GSEA (NES)"), "module1_gsea_heatmap")


def _render_tab3_spatial_msi() -> None:
    st.header("3. Spatial MALDI-MSI (Single- or Dual-Polarity)")

    modes = [
        "Built-in Demo Spatial Cube" if st.session_state["demo_loaded"] else "Custom .imzML Upload / Local Folder Scan",
        "METASPACE Public Search",
        "Opt-in Legacy Case Study 1 (PDAC 5-Panel Flow Audit)",
    ]
    if st.session_state["demo_loaded"]:
        modes.insert(1, "Custom .imzML Upload / Local Folder Scan")

    msi_mode = st.radio("Spatial Source", modes, horizontal=True, key="msi_mode")

    if msi_mode == "Opt-in Legacy Case Study 1 (PDAC 5-Panel Flow Audit)":
        pdac_dir = get_pdac_raw_dir()
        st.caption(f"Scanning default PDAC directory: `{pdac_dir}`")
        if not pdac_dir.exists():
            st.warning("PDAC raw .imzML directory was not found on this machine. Switch to Custom .imzML Upload or METASPACE Search to analyze your own datasets.")
            return
        disc = discover_imzml_files(pdac_dir)
        st.dataframe(disc, use_container_width=True)
        if not disc.empty and st.button("Run PDAC 5-Panel Audit on Discovered Slices", key="btn_run_pdac", type="primary"):
            tp = {"SM d34:1": 725.56, "Ceramide d34:1": 560.501, "LPC 20:3": 546.357, "Hypoxanthine": 175.002, "Heme b": 616.177}
            tn = {"Glucose": 215.03, "Lactate": 89.02, "15-HETE": 365.236, "Taurine": 124.007}
            res_list = []
            for _, r in disc.head(8).iterrows():
                cube = load_imzml_cube(r["pos_path"], r["neg_path"], tp, tn, sample_id=r["sample_id"], cache_dir=get_cache_dir(True) / "msi_cache")
                res_list.append(run_pdac_spatial_slice(cube, DEFAULT_PDAC_PARAMS))
            if res_list:
                df_st = pd.DataFrame([x["stats"] for x in res_list])
                st.dataframe(df_st, use_container_width=True)
                _show_and_store_fig(plot_pdac_5panel(res_list), "module2_pdac_5panel")
                if len(df_st) >= 2:
                    c_stats = run_cohort_spatial_stats(df_st)
                    _show_and_store_fig(plot_cohort_paired_comparison(df_st, c_stats), "module2_pdac_cohort")
        return

    if msi_mode == "METASPACE Public Search":
        c1, c2 = st.columns([2, 1])
        with c1:
            q_org = st.text_input("Organism / Taxon Filter (optional)", value="", key="ms2020_org")
            q_txt = st.text_input("METASPACE Query Keyword", value="", key="ms2020_query")
        with c2:
            if st.button("Search METASPACE", key="btn_ms2020_search"):
                try:
                    hits = metaspace_search_datasets(organism=q_org or None, query=q_txt or None, limit=15)
                    st.session_state["msi_discovered_df"] = hits
                except Exception as exc:
                    st.error(f"METASPACE search failed: {exc}")
        if st.session_state["msi_discovered_df"] is not None:
            st.dataframe(st.session_state["msi_discovered_df"], use_container_width=True)
        did_in = st.text_input("METASPACE Dataset ID to Fetch", value="", key="ms2020_did")
        t_df = st.data_editor(st.session_state["msi_targets_df"], num_rows="dynamic", use_container_width=True, key="msi_targets_editor_ms")
        if did_in.strip() and st.button("Fetch METASPACE Ion Cube", key="btn_ms2020_fetch", type="primary"):
            try:
                targets_payload = [
                    {"name": str(r["Ion_Name"]), "formula": str(r.get("Formula", "")), "mz": float(r["mz"]), "polarity": str(r["Polarity"])}
                    for _, r in t_df.dropna(subset=["Ion_Name", "mz"]).iterrows()
                ]
                cube = metaspace_fetch_ion_cube(did_in.strip(), targets_payload, cache_dir=get_cache_dir(True) / "msi_cache")
                st.session_state["msi_cubes"] = {cube.sample_id: cube}
                st.session_state["msi_targets_df"] = t_df
                st.success(f"Fetched METASPACE dataset {cube.sample_id}.")
            except Exception as exc:
                st.error(f"METASPACE fetch error: {exc}")

    elif msi_mode == "Custom .imzML Upload / Local Folder Scan":
        c1, c2 = st.columns(2)
        with c1:
            up_imz = st.file_uploader(
                "Upload matching .imzML + .ibd file pairs (single or dual polarity)",
                type=["imzml", "ibd"],
                accept_multiple_files=True,
                key="msi_up_files",
            )
        with c2:
            folder_in = st.text_input("Or local directory containing .imzML + .ibd files", value="", key="msi_folder_in")

        target_dir: Optional[Path] = None
        if up_imz:
            up_dir = get_cache_dir(create=True) / "uploaded_imzml"
            up_dir.mkdir(parents=True, exist_ok=True)
            for uf in up_imz:
                (up_dir / Path(uf.name).name).write_bytes(uf.getvalue())
            target_dir = up_dir
        elif folder_in.strip():
            cand = Path(folder_in.strip())
            if cand.exists():
                target_dir = cand
            else:
                st.warning(f"Directory does not exist: {cand}")

        if target_dir is not None and st.button("Scan .imzML Files", key="btn_scan_imzml"):
            st.session_state["msi_discovered_df"] = discover_imzml_files(target_dir)

        if st.session_state["msi_discovered_df"] is not None:
            st.dataframe(st.session_state["msi_discovered_df"], use_container_width=True)

        st.subheader("Define Target & Reference Ion Channels")
        t_df = st.data_editor(st.session_state["msi_targets_df"], num_rows="dynamic", use_container_width=True, key="msi_targets_editor_local")
        p1, p2, p3 = st.columns(3)
        with p1:
            tol_val = st.number_input("m/z Tolerance", min_value=0.0001, value=0.05, format="%.4f", key="msi_tol")
        with p2:
            tol_mode = st.selectbox("Tolerance Unit", ["da", "ppm"], index=0, key="msi_tol_mode")
        with p3:
            norm_mode = st.selectbox("Normalization", ["tic", "raw", "rms", "median"], index=0, key="msi_norm_mode")

        if st.session_state["msi_discovered_df"] is not None and not st.session_state["msi_discovered_df"].empty:
            if st.button("Extract & Analyze All Discovered Slices", key="btn_run_generic_imzml", type="primary"):
                disc_df = st.session_state["msi_discovered_df"]
                targets_pos = {
                    str(r["Ion_Name"]): float(r["mz"])
                    for _, r in t_df.dropna(subset=["Ion_Name", "mz"]).iterrows()
                    if str(r["Polarity"]).strip().lower().startswith("p")
                }
                targets_neg = {
                    str(r["Ion_Name"]): float(r["mz"])
                    for _, r in t_df.dropna(subset=["Ion_Name", "mz"]).iterrows()
                    if str(r["Polarity"]).strip().lower().startswith("n")
                }
                cubes: Dict[str, SpatialIonCube] = {}
                for _, row in disc_df.iterrows():
                    cube = load_imzml_cube(
                        row["pos_path"],
                        row["neg_path"],
                        targets_pos=targets_pos,
                        targets_neg=targets_neg,
                        sample_id=str(row["sample_id"]),
                        tol=float(tol_val),
                        tol_mode=tol_mode,
                        cache_dir=get_cache_dir(True) / "msi_cache",
                    )
                    cubes[cube.sample_id] = cube
                st.session_state["msi_cubes"] = cubes
                st.session_state["msi_targets_df"] = t_df
                st.success(f"Loaded {len(cubes)} MSI slice(s).")

    # Shared Interactive Bivariate Compartment Analysis on active cubes
    cubes_dict: Dict[str, SpatialIonCube] = st.session_state["msi_cubes"]
    if cubes_dict:
        first_cube = next(iter(cubes_dict.values()))
        ion_choices = list(first_cube.ions.keys())
        t_cur = st.session_state["msi_targets_df"]
        default_refs = [r for r in t_cur.loc[t_cur["Role"].astype(str).str.lower() == "reference", "Ion_Name"] if r in ion_choices] or ion_choices[:1]
        default_targs = [t for t in t_cur.loc[t_cur["Role"].astype(str).str.lower() == "target", "Ion_Name"] if t in ion_choices] or ion_choices[-1:]

        c_i1, c_i2, c_i3, c_i4 = st.columns(4)
        with c_i1:
            ref_sel = st.multiselect("Reference Zone Ion(s)", ion_choices, default=default_refs, key="msi_ref_ions")
        with c_i2:
            targ_sel = st.multiselect("Target Compartment Ion(s)", ion_choices, default=default_targs, key="msi_targ_ions")
        with c_i3:
            xg = st.slider("Reference Gate (X)", 0.05, 0.95, 0.50, 0.05, key="msi_xgate")
        with c_i4:
            yg = st.slider("Target Gate (Y)", 0.05, 0.95, 0.50, 0.05, key="msi_ygate")

        norm_use = st.session_state.get("msi_norm_mode", "tic")
        if ref_sel and targ_sel and st.button("Run Bivariate Spatial Segregation Analysis", key="btn_run_biv_msi", type="primary"):
            res_list = []
            for sid, cb in cubes_dict.items():
                res = run_generic_bivariate_msi(
                    cb,
                    target_ion_names=targ_sel,
                    ref_ion_names=ref_sel,
                    x_gate=float(xg),
                    y_gate=float(yg),
                    normalization=norm_use,
                )
                res_list.append(res)
            st.session_state["msi_results"] = res_list
            cohort_df = pd.DataFrame([x["stats"] for x in res_list])
            st.session_state["msi_cohort_df"] = cohort_df
            st.session_state["tables"]["module2_generic_spatial_stats"] = cohort_df
            _power_msgs = _spatial_power_warnings(cohort_df)

            # Was the smallest block-permutation
            # p across slices, a "ratio > 1.2" direction and an effect of
            # ratio / 5.0. Slices are now combined into one test and direction
            # comes from the card; see score_spatial_cohort_against_card.
            _sp_items = score_spatial_cohort_against_card(
                st.session_state["card"], cohort_df, "/".join(targ_sel)
            )
            _sp_items[0].warnings = list(_sp_items[0].warnings) + list(_power_msgs)
            _upsert_evidence("module2", _sp_items[0])

        if st.session_state["msi_results"]:
            for idx, r in enumerate(st.session_state["msi_results"][:4]):
                _show_and_store_fig(
                    plot_generic_spatial_panel(
                        r,
                        x_label=", ".join(ref_sel),
                        y_label=", ".join(targ_sel),
                        x_gate=float(xg),
                        y_gate=float(yg),
                    ),
                    f"module2_spatial_panel_{idx + 1}",
                )
            if first_cube.mean_mz_pos is not None and first_cube.mean_int_pos is not None:
                pos_t = {
                    name: (first_cube.target_mzs.get(name, 0.0), 0.1)
                    for name, pol in first_cube.polarities.items()
                    if pol == "pos" and name in first_cube.target_mzs
                }
                if pos_t:
                    _show_and_store_fig(
                        plot_mean_spectrum_qc(first_cube.mean_mz_pos, first_cube.mean_int_pos, pos_t, polarity_label="Positive Mode"),
                        "module2_mean_spectrum_pos",
                    )

            st.dataframe(st.session_state["msi_cohort_df"], use_container_width=True)
            if len(st.session_state["msi_cohort_df"]) >= 2:
                cohort_stats = run_generic_cohort_spatial_stats(st.session_state["msi_cohort_df"])
                st.json(cohort_stats)


def _render_tab4_gc_lc_ms() -> None:
    st.header("4. GC-MS / LC-MS Annotation Audit & Multivariate Stats")

    modes = [
        "Upload CSV / TSV / Excel (Features-as-Rows or Samples-as-Rows)",
        "NIH Metabolomics Workbench API",
    ]
    if st.session_state["demo_loaded"]:
        modes.insert(0, "Active Demo LC-MS Table (with 4 Planted QC Traps)")

    ms_mode = st.radio("MS Input Source", modes, horizontal=True, key="ms_mode")

    if ms_mode == "Upload CSV / TSV / Excel (Features-as-Rows or Samples-as-Rows)":
        u1, u2 = st.columns(2)
        with u1:
            up_ms = st.file_uploader("Upload GC-MS or LC-MS Table", type=["csv", "tsv", "xlsx", "xls"], key="ms_up_file")
        with u2:
            up_ms_meta = st.file_uploader("Optional External Sample Metadata CSV/Excel", type=["csv", "tsv", "xlsx", "xls"], key="ms_up_meta")

        if up_ms is not None:
            raw_bytes = up_ms.getvalue()
            sheets = list_excel_sheets(raw_bytes)
            c_p1, c_p2, c_p3 = st.columns(3)
            with c_p1:
                sheet = st.selectbox("Excel Worksheet", sheets, key="ms_sheet") if sheets else 0
            with c_p2:
                orient = st.selectbox("Table Orientation", ["auto", "features_as_rows", "samples_as_rows"], key="ms_orient")
            with c_p3:
                hdr_row = st.number_input("Header Row Index", min_value=0, max_value=20, value=0, key="ms_hdr_row")

            raw_df = _load_table_from_bytes(raw_bytes, up_ms.name, sheet_name=sheet, header_row=int(hdr_row))
            if st.button("Parse MS Table", key="btn_parse_ms", type="primary"):
                try:
                    mat_df, meta_df, ann_df = parse_omics_table(raw_df, orientation=orient)
                    if up_ms_meta is not None:
                        mbytes = up_ms_meta.getvalue()
                        msheets = list_excel_sheets(mbytes)
                        msheet = st.selectbox("Meta Sheet", msheets, key="ms_meta_sheet") if msheets else 0
                        ext_m = _load_table_from_bytes(mbytes, up_ms_meta.name, sheet_name=msheet)
                        if not pd.api.types.is_numeric_dtype(ext_m.iloc[:, 0]):
                            ext_m = ext_m.set_index(ext_m.columns[0])
                        ext_m.index = ext_m.index.astype(str)
                        meta_df = ext_m
                    st.session_state["met_raw_df"] = raw_df
                    st.session_state["met_matrix_df"] = mat_df
                    st.session_state["met_clean_matrix_df"] = mat_df
                    st.session_state["met_meta_df"] = meta_df
                    st.session_state["met_ann_df"] = ann_df
                    st.session_state["met_qc_df"] = None
                    st.session_state["extra_files"]["inputs/ms_input.csv"] = raw_df.to_csv(index=False).encode("utf-8")
                    st.session_state["extra_files"]["inputs/ms_metadata.csv"] = meta_df.to_csv(index=True).encode("utf-8")
                    st.success(f"Parsed matrix: {mat_df.shape[0]} samples x {mat_df.shape[1]} features.")
                except Exception as exc:
                    st.error(f"Failed to parse MS table: {exc}")

    elif ms_mode == "NIH Metabolomics Workbench API":
        mw_source = st.radio(
            "Data source",
            ["Live server (local backup fallback)", "Saved local snapshot only"],
            horizontal=True,
            key="mw_data_source",
        )
        mw_prefer = "live" if mw_source.startswith("Live") else "snapshot"
        mw_fallback = mw_source.startswith("Live")
        c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
        with c1:
            mw_study = st.text_input("Study ID (e.g. ST004767)", value="ST004767", key="mw_study_id")
        with c2:
            mw_analysis = st.text_input("Optional Analysis ID (e.g. AN008060)", value="", key="mw_analysis_id")
        with c3:
            if st.button("Fetch Workbench Study", key="btn_fetch_mw", type="primary"):
                try:
                    import warnings as _warnings
                    cdir = get_cache_dir(create=True) / "mw_cache"
                    used_fallback = False
                    fallback_msg = ""
                    if mw_analysis.strip():
                        with _warnings.catch_warnings(record=True) as caught:
                            _warnings.simplefilter("always", RuntimeWarning)
                            mat_df, meta_df, _ = fetch_metabolomics_workbench_analysis(
                                mw_analysis.strip(),
                                mw_study.strip(),
                                cache_dir=cdir,
                                prefer=mw_prefer,
                                fallback_to_snapshot=mw_fallback,
                            )
                        for w in caught:
                            if "local backup snapshot" in str(w.message):
                                used_fallback = True
                                fallback_msg = str(w.message)
                    else:
                        mat_df, meta_df, mw_info = fetch_metabolomics_workbench(
                            mw_study.strip(),
                            cache_dir=cdir,
                            prefer=mw_prefer,
                            fallback_to_snapshot=mw_fallback,
                        )
                        prov = mw_info.get("provenance", {})
                        if prov.get("source") == "snapshot_fallback":
                            used_fallback = True
                            fallback_msg = (
                                f"Live Metabolomics Workbench fetch failed for {mw_study.strip()} "
                                f"({prov.get('fallback_reason', 'server unavailable')}); "
                                "loaded verified local backup snapshot instead."
                            )
                    st.session_state["met_matrix_df"] = mat_df
                    st.session_state["met_clean_matrix_df"] = mat_df
                    st.session_state["met_meta_df"] = meta_df
                    st.session_state["met_ann_df"] = pd.DataFrame({"Feature": mat_df.columns}, index=mat_df.columns)
                    st.session_state["met_qc_df"] = None
                    st.session_state["module_params"]["module3_tabular_omics"] = {
                        "source_type": "metabolomics_workbench",
                        "study_id": mw_study.strip(),
                        "analysis_id": mw_analysis.strip() or None,
                    }
                    if used_fallback:
                        st.warning(fallback_msg)
                    st.success(f"Loaded {mw_study}: {mat_df.shape[0]} samples x {mat_df.shape[1]} features.")
                except Exception as exc:
                    st.error(f"Workbench fetch failed: {exc}")

    if st.session_state["met_matrix_df"] is None:
        st.caption("Upload a CSV/Excel table, fetch a Workbench study, or load the Built-in Demo Dataset in the sidebar.")
        return

    mat_df: pd.DataFrame = st.session_state["met_matrix_df"]
    meta_df: pd.DataFrame = st.session_state["met_meta_df"]
    ann_df: pd.DataFrame = st.session_state["met_ann_df"]

    # Principled Annotation QC Panel
    st.subheader("Principled Chemical & Database Bias QC Audit")
    qc_c1, qc_c2, qc_c3, qc_c4, qc_c5 = st.columns(5)
    with qc_c1:
        assay_sel = st.selectbox("Assay Type", ["auto", "lcms", "gcms"], index=0, key="qc_assay")
    with qc_c2:
        max_ppm = st.number_input("Max |ppm|", min_value=0.5, value=5.0, step=0.5, key="qc_ppm")
    with qc_c3:
        mzc_min = st.number_input("Min mzCloud / EI%", min_value=0.0, value=70.0, step=5.0, key="qc_mzc")
    with qc_c4:
        ei_min = st.number_input("Min NIST EI (0-999)", min_value=0.0, value=700.0, step=25.0, key="qc_ei")
    with qc_c5:
        ri_delta = st.number_input("Max |RI delta|", min_value=5.0, value=30.0, step=5.0, key="qc_ri")

    org_ctx = st.session_state["organism_context"]
    if st.button("Run Annotation QC Audit", key="btn_run_qc"):
        qc_res = audit_annotations(
            ann_df,
            organism_context=org_ctx,
            assay_type=assay_sel,
            mzcloud_min=float(mzc_min),
            ei_min_999=float(ei_min),
            max_ppm=float(max_ppm),
            max_ri_delta=float(ri_delta),
        )
        st.session_state["met_qc_df"] = qc_res
        st.session_state["tables"]["module3_qc_audit"] = pd.concat([ann_df, qc_res], axis=1)

    if st.session_state["met_qc_df"] is not None:
        qc_cur = st.session_state["met_qc_df"]
        if qc_cur.attrs.get("hmdb_bias_warning"):
            frac_pct = qc_cur.attrs.get("hmdb_fraction", 0.0) * 100.0
            st.warning(
                f"Database-Bias Alert ({org_ctx} mode): {frac_pct:.1f}% of annotations carry HMDB IDs without a plant/natural-product database cross-reference (KEGG/LOTUS/KNApSAcK). Interpret unverified mammalian hits cautiously."
            )

        counts = qc_cur["qc_status"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        pass_cnt = int(qc_cur["qc_status"].astype(str).str.startswith("Pass").sum())
        m1.metric("QC Verified (Pass)", f"{pass_cnt} / {len(qc_cur)}")
        m2.metric("Xeno / Drug Stems", int(qc_cur["xenobiotic_flag"].sum()))
        m3.metric("Halogen / Lab Bleed", int((qc_cur["halogen_flag"] | qc_cur["lab_bleed_flag"]).sum()))
        m4.metric("Context Mismatches", int(qc_cur["context_mismatch_flag"].sum()))

        with st.expander("View QC Status Breakdown & Flagged Compounds", expanded=False):
            st.dataframe(counts.rename("Count"), use_container_width=True)
            joined_qc = pd.concat([ann_df, qc_cur], axis=1)
            if st.session_state["met_lotus_df"] is not None:
                joined_qc = pd.concat([joined_qc, st.session_state["met_lotus_df"]], axis=1)
            flagged_only = st.checkbox("Show flagged / non-Pass features only", value=False, key="qc_show_flagged")
            view_df = joined_qc[~joined_qc["qc_status"].astype(str).str.startswith("Pass")] if flagged_only else joined_qc
            st.dataframe(view_df.head(100), use_container_width=True)

        # Optional Wikidata / LOTUS Taxon Lookup
        with st.expander("Optional: Cross-Match Formulas vs. Wikidata / LOTUS Natural-Product DB", expanded=False):
            lc1, lc2 = st.columns([2, 1])
            with lc1:
                taxon_in = st.text_input("Scientific Taxon Name (e.g. Parthenium argentatum)", value="", key="lotus_taxon")
            with lc2:
                if taxon_in.strip() and st.button("Query LOTUS via Wikidata", key="btn_query_lotus"):
                    try:
                        ref_df = fetch_taxon_reference_compounds(taxon_in.strip(), fail_silently=False)
                        matched_df = cross_match_taxon_formulas(ann_df, ref_df)
                        st.session_state["met_lotus_df"] = matched_df
                        n_hits = int(matched_df["lotus_formula_match"].sum())
                        st.success(f"Fetched {len(ref_df)} LOTUS formulas for {taxon_in.strip()}; matched {n_hits} dataset features.")
                    except Exception as exc:
                        st.error(f"LOTUS lookup failed: {exc}")

    # Multivariate & Differential Stats
    st.divider()
    st.subheader("Preprocessing, Ordination & Differential Analysis")
    filter_pass = False
    if st.session_state["met_qc_df"] is not None:
        filter_pass = st.checkbox("Restrict statistics to QC-Verified (Pass*) features only", value=True, key="ms_filter_qc")

    active_mat = mat_df
    if filter_pass and st.session_state["met_qc_df"] is not None:
        qc_cur = st.session_state["met_qc_df"]
        keep = [c for c in mat_df.columns if c in qc_cur.index and str(qc_cur.loc[c, "qc_status"]).startswith("Pass")]
        if keep:
            active_mat = mat_df[keep]
    st.session_state["met_clean_matrix_df"] = active_mat

    p_c1, p_c2, p_c3, p_c4 = st.columns(4)
    with p_c1:
        imp_opt = st.selectbox("Imputation", ["half_min", "zero", "median"], key="ms_impute")
    with p_c2:
        use_log2 = st.checkbox("Log2 Transform", value=True, key="ms_log2")
    with p_c3:
        scale_opt = st.selectbox("Scaling", ["pareto", "zscore", "none"], key="ms_scaling")
    with p_c4:
        max_hm = st.number_input("Heatmap Top Features", min_value=10, max_value=150, value=60, key="ms_hm_cap")

    meta_cols = [str(c) for c in meta_df.columns]
    g_c1, g_c2, g_c3 = st.columns(3)
    with g_c1:
        ms_gcol = st.selectbox("Grouping Column", meta_cols, key="ms_gcol")
        grp_levels = sorted(meta_df[ms_gcol].astype(str).unique().tolist())
    with g_c2:
        ms_ga = st.selectbox("Group A (Case / Target)", grp_levels, index=0, key="ms_ga")
    with g_c3:
        gb_opts = ["(All Others)"] + [g for g in grp_levels if g != ms_ga]
        ms_gb_raw = st.selectbox("Group B (Reference)", gb_opts, index=1 if len(gb_opts) > 1 else 0, key="ms_gb")
        ms_gb = None if ms_gb_raw == "(All Others)" else ms_gb_raw

    ms_two_factor = st.checkbox("Also run Two-Factor OLS (e.g. Condition + Genotype)", value=False, key="ms_two_factor")
    fa_c, fa_p, fb_c, fb_p = ms_gcol, ms_ga, ms_gcol, (ms_gb or grp_levels[-1])
    if ms_two_factor and len(meta_cols) >= 2:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            fa_c = st.selectbox("MS Factor A Column", meta_cols, index=0, key="ms_ols_fa")
        with f2:
            fa_p = st.selectbox("MS Factor A Level", sorted(meta_df[fa_c].astype(str).unique()), key="ms_ols_fap")
        with f3:
            fb_c = st.selectbox("MS Factor B Column", meta_cols, index=1, key="ms_ols_fb")
        with f4:
            fb_p = st.selectbox("MS Factor B Level", sorted(meta_df[fb_c].astype(str).unique()), key="ms_ols_fbp")

    if st.button("Run PCA, Clustered Heatmap & Differential Stats", key="btn_run_ms_stats", type="primary"):
        try:
            scaled_df = preprocess_matrix(active_mat, impute=imp_opt, log2=use_log2, scaling=scale_opt)
            scores_df, var_exp, _ = run_pca(scaled_df)
            diff_df = run_differential_metabolites(active_mat, meta_df, group_col=ms_gcol, group_a=ms_ga, group_b=ms_gb, log2_for_tests=use_log2)
            st.session_state["met_de_df"] = diff_df
            st.session_state["tables"]["module3_differential_features"] = diff_df

            if len(grp_levels) >= 3:
                anova_df = run_multigroup_anova(active_mat, meta_df, group_col=ms_gcol, log2_transform=use_log2)
                st.session_state["met_anova_df"] = anova_df
                st.session_state["tables"]["module3_multigroup_anova"] = anova_df

            if ms_two_factor and len(meta_cols) >= 2:
                log_mat = preprocess_matrix(active_mat, impute=imp_opt, log2=True, scaling="none")
                ols_ms = run_two_factor_ols(log_mat.T, meta_df, fa_c, fa_p, fb_c, fb_p)
                st.session_state["met_ols_df"] = ols_ms
                st.session_state["tables"]["module3_two_factor_ols"] = ols_ms

            c_p1, c_p2 = st.columns(2)
            with c_p1:
                _show_and_store_fig(plot_pca(scores_df, var_exp, meta_df, ms_gcol, title="MS PCA Scores"), "module3_pca")
            with c_p2:
                _show_and_store_fig(plot_volcano(diff_df, title=f"{ms_ga} vs {ms_gb or 'Rest'} Volcano"), "module3_volcano")

            _show_and_store_fig(
                plot_clustered_heatmap(scaled_df, meta_df, ms_gcol, title="Clustered Feature Heatmap", max_features=int(max_hm)),
                "module3_heatmap",
            )

            sig_m = int((diff_df["fdr_q_value"] < 0.05).sum()) if not diff_df.empty else 0
            # Each declared metabolite target scored
            # on its own with its sign kept, in place of one item built from the
            # largest |Cohen's d| anywhere in the matrix.
            _ms_names = [
                str(t.get("name") or t.get("compound") or t.get("mz") or "unnamed")
                for t in (st.session_state["card"].metabolite_targets or [])
            ]
            for _ev in score_metabolite_targets_against_card(
                st.session_state["card"],
                differential_results_by_name(diff_df, _ms_names),
                # No whole_set_summary here: the app adds
                # its own labelled context row below, and passing both listed one
                # finding twice in the scorecard.
            ):
                _upsert_evidence(f"module3::{_ev.test_name}", _ev)
            _upsert_evidence(
                "module3::context",
                context_item(
                    "GC/LC-MS Metabolomics",
                    f"{ms_ga} vs {ms_gb or 'Rest'}: {sig_m} features with FDR < 0.05",
                    "Descriptive only. A count of significant features across the "
                    "whole matrix is not a test of H1, which names specific targets.",
                ),
            )
            log_for_corr = preprocess_matrix(active_mat, impute=imp_opt, log2=True, scaling="none")
            st.session_state["extra_files"]["inputs/paired_met_matrix.csv"] = log_for_corr.to_csv(index=True).encode("utf-8")
            st.session_state["extra_files"]["inputs/met_de.csv"] = diff_df.to_csv(index=False).encode("utf-8")
            if "inputs/ms_input.csv" in st.session_state["extra_files"]:
                st.session_state["module_params"]["module3_tabular_omics"] = {
                    "source_type": "local_table",
                    "path": "inputs/ms_input.csv",
                    "meta_path": "inputs/ms_metadata.csv",
                    "organism_context": org_ctx,
                    "assay_type": assay_sel,
                    "filter_qc_pass": filter_pass,
                    "group_col": ms_gcol,
                    "group_a": ms_ga,
                    "group_b": ms_gb,
                    "impute": imp_opt,
                    "log2": use_log2,
                    "scaling": scale_opt,
                }
        except Exception as exc:
            st.error(f"MS statistics failed: {exc}")

    if st.session_state["met_de_df"] is not None:
        diff_cur = st.session_state["met_de_df"]
        st.dataframe(diff_cur.head(30), use_container_width=True)
        with st.expander("Signature Metabolite DotPlot (600 DPI)", expanded=False):
            top_ms = [f for f in diff_cur["feature"].head(12).tolist() if f in active_mat.columns]
            if top_ms and ms_gcol in meta_df.columns:
                common_m = [s for s in meta_df.index if s in active_mat.index]
                m_sub = preprocess_matrix(active_mat.loc[common_m, top_ms], impute=imp_opt, log2=True, scaling="none")
                m_grp = meta_df.loc[common_m, ms_gcol].astype(str)
                m_mean = m_sub.groupby(m_grp).mean()
                m_z = ((m_mean - m_mean.mean(axis=0)) / m_mean.std(axis=0).replace(0.0, 1.0)).fillna(0.0)
                q_lut_m = dict(zip(diff_cur["feature"].astype(str), pd.to_numeric(diff_cur["fdr_q_value"], errors="coerce").fillna(1.0)))
                m_size = pd.DataFrame(
                    {f: [min(-math.log10(max(float(q_lut_m.get(f, 1.0)), 1e-12)), 6.0) for _ in m_z.index] for f in m_z.columns},
                    index=m_z.index,
                )
                m_sig = pd.DataFrame(
                    {f: ["*" if float(q_lut_m.get(f, 1.0)) < 0.05 else "" for _ in m_z.index] for f in m_z.columns},
                    index=m_z.index,
                )
                fig_ms_dp = plot_multiomic_dotplot(
                    m_z, m_size, sig_mask_df=m_sig, color_label="Scaled Log2 Abundance (Z)", size_label="-log10(FDR)",
                    title="GC/LC-MS Signature\nMetabolite DotPlot", title_position="left_vertical", size_vmax=6.0,
                )
                _show_and_store_fig(fig_ms_dp, "module3_signature_dotplot", dpi=600, store_svg=True)
                dl_m1, dl_m2 = st.columns(2)
                with dl_m1:
                    st.download_button(
                        "Download Metabolite DotPlot (600 DPI PNG)",
                        data=st.session_state["figures"]["module3_signature_dotplot"],
                        file_name="moth_metabolomics_dotplot_600dpi.png",
                        mime="image/png",
                        key="ms_dp_dl",
                    )
                with dl_m2:
                    st.download_button(
                        "Download Metabolite DotPlot (SVG)",
                        data=st.session_state["figures_svg"]["module3_signature_dotplot"],
                        file_name="moth_metabolomics_dotplot.svg",
                        mime="image/svg+xml",
                        key="ms_dp_dl_svg",
                    )
        top_feats = diff_cur["feature"].head(6).tolist()
        sel_feats = st.multiselect("Features for Boxplots", active_mat.columns.tolist(), default=[f for f in top_feats if f in active_mat.columns][:4], key="ms_box_feats")
        if sel_feats:
            _show_and_store_fig(
                plot_feature_boxplots(active_mat, meta_df, ms_gcol, sel_feats, title="Selected Metabolite Distributions"),
                "module3_boxplots",
            )


def _render_tab5_cross_modal() -> None:
    st.header("5. Cross-Modal Compare (Transcriptomics vs. Metabolomics)")

    rna_mat: Optional[pd.DataFrame] = st.session_state["rna_matrix_df"]
    met_mat: Optional[pd.DataFrame] = (
        st.session_state["met_clean_matrix_df"]
        if st.session_state["met_clean_matrix_df"] is not None
        else st.session_state["met_matrix_df"]
    )
    rna_de: Optional[pd.DataFrame] = st.session_state["rna_de_df"]
    met_de: Optional[pd.DataFrame] = st.session_state["met_de_df"]

    sub_paired, sub_unpaired = st.tabs(["Paired Sample Correlation (Spearman / Pearson)", "Unpaired Pathway-Direction Concordance"])

    with sub_paired:
        if rna_mat is None or met_mat is None:
            st.info("Load expression/abundance matrices in both Tab 2 (Transcriptomics) and Tab 4 (GC/LC-MS) — or click **Load Built-in Demo Dataset** in the sidebar — to run sample-paired correlation.")
        else:
            shared_ids = [str(s) for s in rna_mat.index if str(s) in {str(m) for m in met_mat.index}]
            st.write(f"**Overlapping Sample IDs:** {len(shared_ids)} ({', '.join(shared_ids[:8])}{'...' if len(shared_ids) > 8 else ''})")
            if len(shared_ids) < 3:
                st.warning("Fewer than 3 matching sample IDs were found across RNA and MS matrices. Ensure sample column names match, or use the Unpaired Pathway Concordance tab.")
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    corr_method = st.selectbox("Correlation Method", ["spearman", "pearson"], key="cm_method")
                with c2:
                    top_r = st.slider("Top-Variance Genes", 5, 60, 25, key="cm_top_r")
                with c3:
                    top_m = st.slider("Top-Variance Metabolites", 5, 60, 25, key="cm_top_m")

                if st.button("Compute Cross-Modal Correlation Matrix", key="btn_run_cm_paired", type="primary"):
                    met_log = preprocess_matrix(met_mat, impute="half_min", log2=True, scaling="none")
                    corr_df = run_paired_cross_modal_correlation(rna_mat, met_log, method=corr_method, top_rna=top_r, top_met=top_m)
                    st.session_state["cm_corr_df"] = corr_df
                    st.session_state["tables"]["module5_cross_modal_correlation"] = corr_df
                    st.session_state["extra_files"]["inputs/paired_rna_matrix.csv"] = rna_mat.to_csv(index=True).encode("utf-8")
                    st.session_state["extra_files"]["inputs/paired_met_matrix.csv"] = met_log.to_csv(index=True).encode("utf-8")
                    st.session_state["module_params"]["module5_cross_modal"] = {
                        "mode": "paired",
                        "method": corr_method,
                        "rna_matrix_path": "inputs/paired_rna_matrix.csv",
                        "met_matrix_path": "inputs/paired_met_matrix.csv",
                        "top_rna": top_r,
                        "top_met": top_m,
                    }
                    sig_p = int((corr_df["fdr"] < 0.05).sum()) if not corr_df.empty else 0
                    top_r_abs = float(corr_df["abs_r"].max()) if not corr_df.empty else 0.0
                    # Unsigned |r| cannot be compared
                    # against a predicted direction, and the card declares no
                    # predicted sign for any RNA/metabolite pair. Context, not a test.
                    _upsert_evidence(
                        "module5::context",
                        context_item(
                            "Cross-Modal Correlation",
                            f"Paired {corr_method.capitalize()} RNA vs MS: "
                            f"{sig_p} pairs with FDR < 0.05 (max |r| = {top_r_abs:.2f})",
                            "Descriptive only. The correlation magnitude is unsigned and "
                            "the card declares no predicted sign for any pair, so this "
                            "cannot test H1.",
                        ),
                    )

                if st.session_state["cm_corr_df"] is not None and not st.session_state["cm_corr_df"].empty:
                    cdf = st.session_state["cm_corr_df"]
                    _show_and_store_fig(plot_cross_modal_correlation_heatmap(cdf), "module5_correlation_heatmap")
                    st.dataframe(cdf.head(30), use_container_width=True)

                    sc1, sc2 = st.columns(2)
                    with sc1:
                        g_pick = st.selectbox("Inspect Gene", sorted(cdf["gene"].unique().tolist()), key="cm_pick_gene")
                    with sc2:
                        m_pick = st.selectbox("Inspect Metabolite", sorted(cdf["metabolite"].unique().tolist()), key="cm_pick_met")
                    met_log = preprocess_matrix(met_mat, impute="half_min", log2=True, scaling="none")
                    meta_for_plot = (
                        st.session_state["met_meta_df"]
                        if st.session_state["met_meta_df"] is not None
                        else st.session_state["rna_meta_raw"]
                    )
                    gcol_plot = "Condition" if (meta_for_plot is not None and "Condition" in meta_for_plot.columns) else (
                        "Group" if (meta_for_plot is not None and "Group" in meta_for_plot.columns) else None
                    )
                    _show_and_store_fig(
                        plot_paired_scatter(rna_mat, met_log, g_pick, m_pick, metadata_df=meta_for_plot, group_col=gcol_plot, method=corr_method),
                        "module5_paired_scatter",
                    )

    with sub_unpaired:
        if rna_de is None or met_de is None:
            st.info("Run Differential Expression in Tab 2 AND Differential Features in Tab 4 (even from completely separate cohorts) to compare pathway directionality.")
        else:
            if st.button("Compute Unpaired Pathway Concordance", key="btn_run_cm_unpaired", type="primary"):
                conc_df = run_unpaired_pathway_concordance(rna_de, met_de)
                st.session_state["cm_conc_df"] = conc_df
                st.session_state["tables"]["module5_pathway_concordance"] = conc_df
            if st.session_state["cm_conc_df"] is not None:
                conc_cur = st.session_state["cm_conc_df"]
                _show_and_store_fig(plot_unpaired_concordance_quadrant(conc_cur), "module5_pathway_concordance")
                both_conc = conc_cur.dropna(subset=["rna_mean_lfc", "met_mean_lfc"])
                if not both_conc.empty:
                    c_df_cm = both_conc.set_index("pathway")[["rna_mean_lfc", "met_mean_lfc"]].rename(
                        columns={"rna_mean_lfc": "Transcriptomics", "met_mean_lfc": "Metabolomics"}
                    )
                    s_df_cm = pd.DataFrame(
                        {
                            "Transcriptomics": both_conc.set_index("pathway")["n_genes"].astype(float),
                            "Metabolomics": both_conc.set_index("pathway")["n_metabolites"].astype(float),
                        },
                        index=c_df_cm.index,
                    )
                    fig_cm_dp = plot_multiomic_dotplot(
                        c_df_cm, s_df_cm, color_label="Mean log2FC", size_label="Matched Features (n)",
                        title="Cross-Modal\nPathway DotPlot", title_position="left_vertical",
                    )
                    _show_and_store_fig(fig_cm_dp, "module5_cross_modal_dotplot", dpi=600, store_svg=True)
                    dl_c1, dl_c2 = st.columns(2)
                    with dl_c1:
                        st.download_button(
                            "Download Cross-Modal DotPlot (600 DPI PNG)",
                            data=st.session_state["figures"]["module5_cross_modal_dotplot"],
                            file_name="moth_cross_modal_dotplot_600dpi.png",
                            mime="image/png",
                            key="cm_dp_dl",
                        )
                    with dl_c2:
                        st.download_button(
                            "Download Cross-Modal DotPlot (SVG)",
                            data=st.session_state["figures_svg"]["module5_cross_modal_dotplot"],
                            file_name="moth_cross_modal_dotplot.svg",
                            mime="image/svg+xml",
                            key="cm_dp_dl_svg",
                        )
                st.dataframe(conc_cur, use_container_width=True)


def _render_tab6_export() -> None:
    st.header("6. Glass-Box Reproducibility Export")
    card: HypothesisCard = st.session_state["card"]
    ev_items = list(st.session_state["evidence_map"].values())
    scorecard = summarize_scorecard(card, ev_items)
    manifest = generate_manifest_json(card, st.session_state["module_params"], scorecard=scorecard)
    script_src = generate_reproduce_script(manifest)

    st.metric("Final Scorecard Verdict", scorecard.overall_verdict)
    if ev_items:
        _show_scorecard_table(scorecard.items)

    zip_bytes = build_reproducibility_bundle_bytes(
        manifest,
        figures=st.session_state["figures"],
        tables=st.session_state["tables"],
        extra_files=st.session_state["extra_files"],
    )
    st.download_button(
        "Download Self-Contained Glass-Box Reproducibility ZIP",
        data=zip_bytes,
        file_name=f"{card.id.lower()}_moth_bundle.zip",
        mime="application/zip",
        type="primary",
        key="btn_download_zip",
    )
    st.caption(
        f"Bundle includes `hypothesis_manifest.json`, runnable `reproduce_analysis.py`, "
        f"{len(st.session_state['extra_files'])} bundled input CSV(s), "
        f"{len(st.session_state['tables'])} output table(s), and {len(st.session_state['figures'])} high-DPI figure(s)."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.expander("Preview hypothesis_manifest.json", expanded=False):
            st.code(json.dumps(manifest, indent=2, default=str), language="json")
        with st.expander("Preview Hypothesis YAML", expanded=False):
            st.code(card_to_yaml(card), language="yaml")
    with c2:
        with st.expander("Preview reproduce_analysis.py", expanded=True):
            st.code(script_src, language="python")


def main() -> None:
    st.set_page_config(
        page_title="MOTH: Multi-Omic Testing of Hypotheses",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    _render_sidebar()

    tabs = st.tabs(
        [
            "1. Start & Hypothesis",
            "2. Transcriptomics",
            "3. Spatial MALDI-MSI",
            "4. GC-MS / LC-MS",
            "5. Cross-Modal Compare",
            "6. Glass-Box Export",
        ]
    )
    with tabs[0]:
        _render_tab1_hypothesis()
    with tabs[1]:
        _render_tab2_transcriptomics()
    with tabs[2]:
        _render_tab3_spatial_msi()
    with tabs[3]:
        _render_tab4_gc_lc_ms()
    with tabs[4]:
        _render_tab5_cross_modal()
    with tabs[5]:
        _render_tab6_export()


if __name__ == "__main__":
    main()
