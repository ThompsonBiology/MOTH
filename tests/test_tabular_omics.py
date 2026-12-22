"""Tests for tabular metabolomics preprocessing, PCA, ANOVA, class ratios, and ST004767."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from moth_omics.paths import get_cache_dir
from moth_omics.core.tabular_omics import (
    audit_ms2_annotations,
    compute_lipid_class_ratios,
    fetch_metabolomics_workbench_analysis,
    preprocess_matrix,
    run_differential_metabolites,
    run_multigroup_anova,
    run_pca,
)


def test_preprocess_pca_and_differential_recovery():
    rng = np.random.default_rng(9)
    a_vals = rng.normal(1000.0, 50.0, size=(4, 5))
    b_vals = rng.normal(100.0, 10.0, size=(4, 5))
    mat = np.vstack([a_vals, b_vals])
    mat[0, 0] = np.nan
    mat[:, 4] = np.hstack([rng.normal(200.0, 15.0, 4), rng.normal(205.0, 15.0, 4)])

    matrix_df = pd.DataFrame(mat, index=[f"S{i}" for i in range(8)], columns=[f"F{j}" for j in range(5)])
    meta_df = pd.DataFrame({"Group": ["A"] * 4 + ["B"] * 4}, index=matrix_df.index)

    scaled = preprocess_matrix(matrix_df, impute="half_min", log2=True, scaling="pareto")
    assert not scaled.isna().any().any()
    scores, var_exp, _ = run_pca(scaled)
    assert scores.shape == (8, 2)
    assert var_exp[0] > 0.7

    diff = run_differential_metabolites(matrix_df, meta_df, group_col="Group", group_a="A", group_b="B")
    f0 = diff[diff["feature"] == "F0"].iloc[0]
    f4 = diff[diff["feature"] == "F4"].iloc[0]
    assert f0["fdr_q_value"] < 0.05
    assert f4["fdr_q_value"] > 0.2


def test_multigroup_anova_and_lipid_class_ratios():
    rng = np.random.default_rng(19)
    samples = [f"S{i:02d}" for i in range(12)]
    groups = ["HighLatex"] * 4 + ["Drought"] * 4 + ["Control"] * 4
    meta_df = pd.DataFrame({"Condition": groups}, index=samples)

    asg = np.concatenate([rng.normal(800.0, 20.0, 4), rng.normal(200.0, 15.0, 8)])
    cer = np.concatenate([rng.normal(95.0, 6.0, 4), rng.normal(100.0, 6.0, 8)])
    hexcer = np.concatenate([rng.normal(95.0, 6.0, 4), rng.normal(100.0, 6.0, 8)])
    free_st = np.concatenate([rng.normal(150.0, 8.0, 4), rng.normal(155.0, 8.0, 8)])
    tg = np.concatenate([rng.normal(400.0, 18.0, 4), rng.normal(405.0, 18.0, 8)])
    lpc_is = np.concatenate([rng.normal(500.0, 10.0, 4), rng.normal(502.0, 10.0, 8)])

    matrix_df = pd.DataFrame(
        {
            "ASG 29:1;O;Hex;FA 18:1": asg,
            "Cer 34:1;O2": cer,
            "HexCer 34:1;O2": hexcer,
            "ST 29:1;O": free_st,
            "TG 52:2": tg,
            "LPC 18:1(d7)": lpc_is,
        },
        index=samples,
    )

    anova_df = run_multigroup_anova(matrix_df, meta_df, group_col="Condition")
    assert len(anova_df) == 6
    asg_row = anova_df[anova_df["feature"] == "ASG 29:1;O;Hex;FA 18:1"].iloc[0]
    assert asg_row["anova_fdr_q"] < 1e-4

    sample_metrics, stats_df = compute_lipid_class_ratios(
        matrix_df, meta_df, group_col="Condition", group_a="HighLatex"
    )
    assert "ASG" in sample_metrics.columns
    assert "Free_ST" in sample_metrics.columns
    assert "ASG / (Cer + HexCer)" in sample_metrics.columns
    assert "ASG / Free_ST" in sample_metrics.columns

    lut = stats_df.set_index("metric")
    assert lut.loc["ASG / (Cer + HexCer)", "fold_change"] > 2.5
    assert lut.loc["ASG / (Cer + HexCer)", "welch_p_value"] < 1e-3
    assert lut.loc["ASG / Free_ST", "fold_change"] > 2.5
    assert lut.loc["TG / (Cer + HexCer)", "welch_p_value"] > 0.1
    assert lut.loc["LPC_IS", "welch_p_value"] > 0.1


def test_audit_ms2_annotations_and_workbench_analysis(require_network):
    require_network("www.metabolomicsworkbench.org")
    df_ann = pd.DataFrame(
        {
            "Compound_name": ["Licoricesaponin J2", "Lenalidomide", "p-Fluorofentanyl", "Unknown peak"],
            "mzCloud Best Match (Thermo)": [82.5, 64.2, 0.0, 45.0],
            "Fragmentation Score (QI)": [60.1, 0.0, 63.0, 12.0],
            "Delta(ppm)": [1.8, 21.0, -4.5, 9.0],
        }
    )
    audit = audit_ms2_annotations(
        df_ann,
        name_col="Compound_name",
        mzcloud_col="mzCloud Best Match (Thermo)",
        frag_col="Fragmentation Score (QI)",
        ppm_col="Delta(ppm)",
    )
    assert list(audit["ms2_verified"]) == [True, False, True, False]
    assert list(audit["ppm_pass"]) == [True, False, True, False]
    assert list(audit["xenobiotic_flag"]) == [False, True, True, False]

    cache_dir = get_cache_dir()
    mat_df, meta_df, qc_cv = fetch_metabolomics_workbench_analysis("AN008060", "ST004767", cache_dir=cache_dir)
    assert mat_df.shape[0] == 210
    assert mat_df.shape[1] >= 850
    assert "Disease Status" in meta_df.columns
    assert float(qc_cv.median()) < 15.0


def test_parse_omics_table_orientations_and_excel_sheets(tmp_path):
    from moth_omics.core.tabular_omics import (
        infer_sample_metadata,
        list_excel_sheets,
        make_unique_labels,
        parse_omics_table,
    )

    assert make_unique_labels(["A", "A_2", "A"]) == ["A", "A_2", "A_3"]

    meta_inferred = infer_sample_metadata(["DR_AZ4-R1", "DR_AZ4-R2", "IR_CAL2-R1", "IR_CAL2-R2"])
    assert meta_inferred.loc["DR_AZ4-R1", "Group"] == "DR_AZ4"
    assert meta_inferred.loc["DR_AZ4-R1", "Factor_1"] == "DR"
    assert meta_inferred.loc["DR_AZ4-R1", "Factor_2"] == "AZ4"

    vendor_df = pd.DataFrame(
        {
            "Compound_name": ["Quercetin", "Quercetin", "Kaempferol"],
            "Formula": ["C15H10O7", "C15H10O7", "C15H10O6"],
            "Delta(ppm)": [1.2, 1.5, -0.8],
            "AVE(DR)": [100.0, 200.0, 150.0],
            "FC(DR/IR)": [1.2, 2.0, 1.1],
            "T-Test": [0.02, 0.01, 0.30],
            "VIP": [1.8, 2.1, 0.7],
            "DR_AZ4-R1": [10.0, 20.0, 30.0],
            "DR_AZ4-R2": [12.0, 22.0, 32.0],
            "IR_CAL2-R1": [5.0, 10.0, 28.0],
            "IR_CAL2-R2": [6.0, 11.0, 29.0],
        }
    )
    mat, meta, ann = parse_omics_table(vendor_df)
    assert mat.shape == (4, 3)
    assert list(mat.columns) == ["Quercetin", "Quercetin_2", "Kaempferol"]
    assert list(mat.index) == ["DR_AZ4-R1", "DR_AZ4-R2", "IR_CAL2-R1", "IR_CAL2-R2"]
    assert "Factor_1" in meta.columns and "Factor_2" in meta.columns

    xlsx_path = tmp_path / "multi.xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        vendor_df.to_excel(writer, sheet_name="SheetOne", index=False)
        pd.DataFrame({"x": [1, 2]}).to_excel(writer, sheet_name="Summary", index=False)
    assert list_excel_sheets(xlsx_path) == ["SheetOne", "Summary"]
    assert list_excel_sheets(xlsx_path.read_bytes()) == ["SheetOne", "Summary"]


def test_principled_audit_annotations_gcms_lcms_lotus_and_heatmap():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from moth_omics.core.tabular_omics import (
        audit_annotations,
        cross_match_taxon_formulas,
        plot_clustered_heatmap,
    )

    # Plant extract containing real plant metabolites, fake drugs, bleeds, mammalian bile acid, and HMDB-only bias
    df = pd.DataFrame(
        {
            "Compound_name": [
                "Alpha-bisabolol",
                "Paclitaxel",
                "Quercetin",
                "Chlorogenic acid",
                "Adafosbuvir",
                "p-Fluorofentanyl",
                "Taurocholic acid",
                "Epsilon-caprolactam",
                "Unverified MS1 peak",
            ],
            "Formula": [
                "C15H26O",
                "C47H51NO14",
                "C15H10O7",
                "C16H18O9",
                "C22H29FN3O10P",
                "C22H27FN2O",
                "C26H45NO7S",
                "C6H11NO",
                "C12H22O11",
            ],
            "Delta(ppm)": [1.0, 1.5, -0.9, 1.2, 2.0, 1.5, 0.8, 1.0, 1.1],
            "mzCloud Best Match (Thermo)": [85.0, 82.0, 91.0, 88.0, 81.0, 79.0, 84.0, 80.0, 10.0],
            "Isotope Similarity (QI)": [95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 99.0],
            "HMDB": ["HMDB01", "HMDB02", "KEGG:C00389", "HMDB03", "HMDB04", "HMDB05", "HMDB06", "HMDB07", "HMDB08"],
        }
    )
    qc = audit_annotations(df, organism_context="plant", assay_type="lcms")
    assert qc.attrs["hmdb_bias_warning"] is True
    # Endogenous plant molecules have zero xenobiotic / halogen / context false-positives
    for idx in range(4):
        assert not qc.loc[idx, "xenobiotic_flag"]
        assert not qc.loc[idx, "halogen_flag"]
        assert not qc.loc[idx, "context_mismatch_flag"]
        assert str(qc.loc[idx, "qc_status"]).startswith("Pass")
    # Antiviral & fluoro drug + mammalian bile acid + caprolactam flagged accurately
    assert bool(qc.loc[4, "xenobiotic_flag"]) and bool(qc.loc[4, "halogen_flag"])
    assert bool(qc.loc[5, "xenobiotic_flag"]) and bool(qc.loc[5, "halogen_flag"])
    assert bool(qc.loc[6, "context_mismatch_flag"])
    assert bool(qc.loc[7, "lab_bleed_flag"])
    # MS1 Isotope Similarity must NOT spoof MS2 verification
    assert not bool(qc.loc[8, "ms2_verified"])

    # GC-MS 0-999 NIST EI scaling + RI delta check
    gc_df = pd.DataFrame(
        {
            "Compound_name": ["L-Proline (2TMS)", "Sucrose (8TMS)"],
            "Formula": ["C11H25NO2Si2", "C36H86O11Si8"],
            "Match_Factor": [850.0, 820.0],
            "RI_Obs": [1305.0, 2650.0],
            "RI_Lib": [1300.0, 2720.0],
        }
    )
    gc_qc = audit_annotations(gc_df, organism_context="plant", assay_type="gcms")
    assert list(gc_qc["ms2_verified"]) == [True, False]
    assert list(gc_qc["lab_bleed_flag"]) == [False, False]

    # Taxon formula cross-match offline test
    ref = pd.DataFrame({"compoundLabel": ["Quercetin"], "formula": ["C15 H10 O7"]})
    lotus = cross_match_taxon_formulas(df, ref)
    assert bool(lotus.loc[2, "lotus_formula_match"]) is True
    assert "Quercetin" in lotus.loc[2, "lotus_matched_compounds"]

    # Heatmap variance cap
    big_scaled = pd.DataFrame(np.random.default_rng(1).normal(0, 1, size=(6, 90)), index=[f"S{i}" for i in range(6)], columns=[f"F{j}" for j in range(90)])
    big_meta = pd.DataFrame({"Group": ["A"] * 3 + ["B"] * 3}, index=big_scaled.index)
    fig_hm = plot_clustered_heatmap(big_scaled, big_meta, "Group", max_features=20)
    assert "(top 20 features)" in fig_hm._suptitle.get_text()
    plt.close(fig_hm)
