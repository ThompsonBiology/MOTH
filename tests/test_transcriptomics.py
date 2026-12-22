"""Tests for out-of-core h5ad slicing, 10x loading, and pseudobulk DE."""

from __future__ import annotations

import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as scipy_io
from scipy import sparse

from moth_omics.core.transcriptomics import (
    inspect_h5ad_metadata,
    load_10x_mtx_replicates,
    load_h5ad_sliced,
    run_bulk_rnaseq_de,
    run_pseudobulk_de,
    run_two_factor_ols,
    score_pathway_zscores,
    test_pathway_permutation_null,
)


def test_h5ad_backed_slicing_matches_in_memory(tmp_path):
    rng = np.random.default_rng(11)
    x = sparse.csr_matrix(rng.poisson(2.0, size=(80, 12)).astype(np.float32))
    obs = pd.DataFrame(
        {
            "broad_celltypes": np.repeat(["Endocrine", "Epithelial", "unknown", "Fibroblast"], 20),
            "pid": np.tile([f"P{i}" for i in range(1, 5)], 20),
        },
        index=[f"cell_{i}" for i in range(80)],
    )
    var = pd.DataFrame(index=[f"G{i}" for i in range(12)])
    adata = ad.AnnData(X=x, obs=obs, var=var)
    h5_path = tmp_path / "test.h5ad"
    adata.write_h5ad(h5_path)

    meta = inspect_h5ad_metadata(h5_path)
    assert meta["shape"] == (80, 12)
    assert "broad_celltypes" in meta["obs_columns"]

    sliced, stats_d = load_h5ad_sliced(
        h5_path,
        target_genes=["G1", "G5", "MISSING_GENE"],
        obs_filter_col="broad_celltypes",
        exclude_values=["unknown"],
    )
    assert stats_d["n_cells_loaded"] == 60
    assert stats_d["valid_genes"] == ["G1", "G5"]
    assert stats_d["missing_genes"] == ["MISSING_GENE"]

    expected = adata[adata.obs["broad_celltypes"] != "unknown", ["G1", "G5"]].X.toarray()
    np.testing.assert_allclose(sliced.X.toarray(), expected)


def test_pseudobulk_de_recovers_patient_signal():
    rng = np.random.default_rng(22)
    n_patients = 12
    cells_per_pat = 25
    n_cells = n_patients * cells_per_pat
    patients = np.repeat([f"P{i:02d}" for i in range(n_patients)], cells_per_pat)
    groups = np.repeat(["Untreated"] * (n_patients // 2) + ["Treated"] * (n_patients // 2), cells_per_pat)
    is_treated = groups == "Treated"

    g_up = np.where(is_treated, rng.normal(2.5, 0.3, n_cells), rng.normal(0.5, 0.3, n_cells))
    g_flat = rng.normal(1.2, 0.3, n_cells)
    x = np.column_stack([np.clip(g_up, 0, None), np.clip(g_flat, 0, None)])

    obs = pd.DataFrame(
        {"pid": patients, "treatment": groups, "celltype": "Endocrine"},
        index=[f"c_{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["PDK4", "CTRL1"]))
    de_df, _ = run_pseudobulk_de(
        adata,
        genes=["PDK4", "CTRL1"],
        group_col="treatment",
        group_a="Treated",
        group_b="Untreated",
        sample_col="pid",
        subset_col="celltype",
        subset_val="Endocrine",
    )
    row_up = de_df[de_df["gene"] == "PDK4"].iloc[0]
    row_ctrl = de_df[de_df["gene"] == "CTRL1"].iloc[0]
    assert row_up["fdr_q_value"] < 0.05
    assert row_up["log2fc"] > 1.0
    assert row_ctrl["fdr_q_value"] > 0.2


def test_load_10x_mtx_replicates_with_custom_prefixes(tmp_path):
    rng = np.random.default_rng(5)
    n_genes, n_cells = 60, 40
    for rep in ("repA", "repB"):
        d = tmp_path / rep
        d.mkdir(parents=True, exist_ok=True)
        mat = sparse.coo_matrix(rng.poisson(4.0, size=(n_genes, n_cells)))
        with gzip.open(d / f"{rep}_matrix.mtx.gz", "wb") as fh:
            scipy_io.mmwrite(fh, mat)
        with gzip.open(d / f"{rep}_barcodes.tsv.gz", "wt", encoding="utf-8") as fh:
            for c in range(n_cells):
                fh.write(f"BARCODE_{c}-1\n")
        with gzip.open(d / f"{rep}_features.tsv.gz", "wt", encoding="utf-8") as fh:
            for g in range(n_genes):
                fh.write(f"LSA_{g:04d}\tGENE_{g}\tGene Expression\n")

    adata, info = load_10x_mtx_replicates(
        {"repA": tmp_path / "repA", "repB": tmp_path / "repB"},
        min_genes=10,
        n_top_genes=40,
        n_pcs=10,
        resolution=0.5,
        use_harmony=False,
    )
    assert info["filtered_cells"] == 80
    assert "X_umap" in adata.obsm
    assert "leiden" in adata.obs.columns


def test_bulk_rnaseq_de_cpm_and_fdr():
    rng = np.random.default_rng(7)
    samples = ["lat_1", "lat_2", "lat_3", "par_1", "par_2", "par_3"]
    n_genes = 200
    counts = np.full((n_genes, 6), 100.0)
    counts[0, :3] = [12000, 14000, 13000]
    counts[0, 3:] = [10, 12, 8]
    counts[1:, :] = rng.poisson(100, size=(n_genes - 1, 6))
    counts_df = pd.DataFrame(counts, index=[f"LSA_{i}" for i in range(n_genes)], columns=samples)
    meta_df = pd.DataFrame(
        {"cell_type": ["Laticifer"] * 3 + ["Parenchyma"] * 3},
        index=samples,
    )
    de_df, log2_cpm = run_bulk_rnaseq_de(
        counts_df, meta_df, group_col="cell_type", group_a="Laticifer", group_b="Parenchyma", min_cpm=1.0
    )
    assert log2_cpm.shape[0] == n_genes
    top = de_df[de_df["gene"] == "LSA_0"].iloc[0]
    assert top["log2fc"] > 7.0
    assert top["fdr_q_value"] < 0.05


def test_two_factor_ols_and_pathway_zscores():
    samples = [
        "p1_in_1", "p1_in_2", "p1_in_3",
        "p1_out_1", "p1_out_2", "p1_out_3",
        "p4_in_1", "p4_in_2", "p4_in_3",
        "p4_out_1", "p4_out_2", "p4_out_3",
    ]
    meta = pd.DataFrame(
        {
            "pair": ["pair1"] * 6 + ["pair4"] * 6,
            "condition": (["indoors"] * 3 + ["outdoors"] * 3) * 2,
        },
        index=samples,
    )
    rng = np.random.default_rng(13)
    age_ind = (meta["pair"] == "pair1").astype(float).values
    env_ind = (meta["condition"] == "outdoors").astype(float).values
    expr = pd.DataFrame(
        {
            sid: [
                4.0 + 1.5 * a - 1.0 * e + float(rng.normal(0, 0.05)),
                3.0 - 0.8 * e + float(rng.normal(0, 0.05)),
                5.0 + 0.0 * a + 0.0 * e + float(rng.normal(0, 0.05)),
            ]
            for sid, a, e in zip(samples, age_ind, env_ind)
        },
        index=["G_AGE_ENV", "G_ENV_DN", "G_FLAT"],
    )
    ols = run_two_factor_ols(
        expr, meta, factor_a_col="pair", factor_a_pos="pair1", factor_b_col="condition", factor_b_pos="outdoors"
    ).set_index("gene")
    assert ols.loc["G_AGE_ENV", "beta_a"] == pytest.approx(1.5, abs=0.15)
    assert ols.loc["G_AGE_ENV", "beta_b"] == pytest.approx(-1.0, abs=0.15)
    assert ols.loc["G_AGE_ENV", "p_a"] < 1e-6
    assert ols.loc["G_ENV_DN", "beta_b"] < -0.6
    assert ols.loc["G_FLAT", "p_a"] > 0.1

    z_pw = score_pathway_zscores(expr, {"SetA": ["G_AGE_ENV", "G_ENV_DN"]}, sample_cols=samples)
    assert z_pw.shape == (1, 12)
    assert float(z_pw.loc["SetA", ["p1_in_1", "p1_in_2", "p1_in_3"]].mean()) > 0.0
    assert float(z_pw.loc["SetA", ["p4_out_1", "p4_out_2", "p4_out_3"]].mean()) < 0.0


def test_two_factor_ols_interaction_and_permutation_null():
    samples = [
        "a0_b0_1", "a0_b0_2", "a0_b0_3",
        "a1_b0_1", "a1_b0_2", "a1_b0_3",
        "a0_b1_1", "a0_b1_2", "a0_b1_3",
        "a1_b1_1", "a1_b1_2", "a1_b1_3",
    ]
    meta = pd.DataFrame(
        {
            "fac_a": ["no", "no", "no", "yes", "yes", "yes"] * 2,
            "fac_b": ["ctrl"] * 6 + ["trt"] * 6,
        },
        index=samples,
    )
    fa = (meta["fac_a"] == "yes").astype(float).values
    fb = (meta["fac_b"] == "trt").astype(float).values
    rng = np.random.default_rng(101)

    rows = []
    genes = []
    # 5 true synergistic interaction + treatment up genes, 45 random background genes
    for i in range(5):
        genes.append(f"UP_INT_{i}")
        rows.append(2.0 + 0.5 * fa + 2.5 * fb + 2.0 * (fa * fb) + rng.normal(0, 0.08, len(samples)))
    for i in range(45):
        genes.append(f"BG_{i}")
        rows.append(4.0 + rng.normal(0, 0.4, len(samples)))
    expr = pd.DataFrame(rows, index=genes, columns=samples)

    ols_int = run_two_factor_ols(
        expr,
        meta,
        factor_a_col="fac_a",
        factor_a_pos="yes",
        factor_b_col="fac_b",
        factor_b_pos="trt",
        include_interaction=True,
    ).set_index("gene")
    assert "beta_ab" in ols_int.columns
    assert "fdr_ab" in ols_int.columns
    assert ols_int.loc["UP_INT_0", "beta_ab"] == pytest.approx(2.0, abs=0.25)
    assert ols_int.loc["UP_INT_0", "fdr_ab"] < 0.01
    assert ols_int.loc["BG_0", "fdr_ab"] > 0.2

    grp_trt = [s for s in samples if "_b1_" in s]
    grp_ctrl = [s for s in samples if "_b0_" in s]
    perm_df = test_pathway_permutation_null(
        expr,
        {
            "True_Set": [f"UP_INT_{i}" for i in range(5)],
            "Null_Set": [f"BG_{i}" for i in range(5)],
        },
        group_a_cols=grp_trt,
        group_b_cols=grp_ctrl,
        n_perm=200,
        seed=7,
    ).set_index("pathway")
    assert perm_df.loc["True_Set", "delta_z"] > 1.2
    assert perm_df.loc["True_Set", "perm_p_value"] < 0.05
    assert perm_df.loc["Null_Set", "perm_p_value"] > 0.10


def test_already_normalized_and_log2_and_precomputed_de():
    from moth_omics.core.transcriptomics import parse_precomputed_de_table, run_bulk_rnaseq_de

    samples = ["C1", "C2", "C3", "T1", "T2", "T3"]
    meta = pd.DataFrame({"Group": ["Ctrl"] * 3 + ["Trt"] * 3}, index=samples)
    # Simulated VST / log2 expression matrix containing negative values
    vst_df = pd.DataFrame(
        {
            "C1": [-1.2, 5.0],
            "C2": [-1.0, 5.1],
            "C3": [-1.1, 4.9],
            "T1": [1.8, 5.0],
            "T2": [1.9, 5.2],
            "T3": [2.0, 4.8],
        },
        index=["GENE_UP", "GENE_FLAT"],
    )
    de_df, log_expr = run_bulk_rnaseq_de(
        vst_df,
        meta,
        group_col="Group",
        group_a="Trt",
        group_b="Ctrl",
        already_normalized=True,
        already_log2=True,
    )
    assert not de_df["log2fc"].isna().any()
    up_row = de_df.set_index("gene").loc["GENE_UP"]
    assert up_row["log2fc"] == pytest.approx(3.0, abs=0.1)
    assert up_row["fdr_q_value"] < 0.01

    pre_raw = pd.DataFrame(
        {
            "gene_symbol": ["HK2", "HMGCR", "GAPDH"],
            "log2FoldChange": [2.4, -1.8, 0.05],
            "pvalue": [1e-5, 2e-4, 0.85],
        }
    )
    parsed = parse_precomputed_de_table(pre_raw)
    assert list(parsed.columns) == ["gene", "log2fc", "pvalue", "padj"]
    assert parsed.iloc[0]["gene"] == "HK2"
    assert float(parsed.iloc[0]["padj"]) < 0.01


def test_signature_dotplot_modes_and_multiomic_dotplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from moth_omics.core.transcriptomics import plot_multiomic_dotplot, plot_paired_dotplot

    rng = np.random.default_rng(7)
    n_cells = 40
    obs = pd.DataFrame(
        {
            "celltype": ["Endocrine"] * 20 + ["Epithelial"] * 20,
            "treatment": (["Untreated"] * 10 + ["CRTl"] * 10) * 2,
        },
        index=[f"C{i}" for i in range(n_cells)],
    )
    X = rng.gamma(1.5, 1.0, size=(n_cells, 4))
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["PDK1", "PDK3", "PDK4", "CASP3"]))

    markers = {"Hypoxia": ["PDK1"], "Warburg": ["PDK3", "PDK4"], "Death": ["CASP3"]}
    # Mode 1: Paired interleaved + left_vertical title
    fig1 = plot_paired_dotplot(
        adata, markers, groupby="celltype", pair_col="treatment", ref_value="Untreated",
        collapse_non_ref="Treated", title="Paired Test", title_position="left_vertical",
    )
    assert any("Paired Test" in t.get_text() for t in fig1.texts)
    plt.close(fig1)

    # Mode 2: Ordered categories + top title
    fig2 = plot_paired_dotplot(
        adata, markers, groupby="treatment", category_order=["Untreated", "CRTl"],
        title="Ordered Test", title_position="top",
    )
    assert fig2._suptitle is not None and "Ordered Test" in fig2._suptitle.get_text()
    plt.close(fig2)

    # Mode 3: Marker-gated fate split
    fig3 = plot_paired_dotplot(
        adata, ["PDK1", "PDK3", "PDK4"], groupby="celltype", gate_gene="CASP3", gate_threshold=1.5,
        title="Fate Split",
    )
    plt.close(fig3)

    # Multi-omic dotplot (Bulk/Pathway/MS/Cross-Modal)
    cdf = pd.DataFrame(
        {"Cold": [-0.1, 1.7], "Drought": [1.4, -0.6], "Salt": [-1.5, 0.1]},
        index=["Rubber_CPT_SRPP", "Inulin_Fructan"],
    )
    sdf = pd.DataFrame(
        {"Cold": [0.2, 0.8], "Drought": [1.6, 0.3], "Salt": [1.2, 0.1]},
        index=cdf.index,
    )
    sig = pd.DataFrame(
        {"Cold": ["", ""], "Drought": ["*", ""], "Salt": ["", ""]},
        index=cdf.index,
    )
    fig_mo = plot_multiomic_dotplot(
        cdf, sdf, feature_groups={"Low Temp": ["Cold"], "Osmotic": ["Drought", "Salt"]},
        sig_mask_df=sig, title="Multi-Omic Test", title_position="top",
    )
    plt.close(fig_mo)

    # Embedded subplot mode (used in Figure 4B)
    host_fig, host_ax = plt.subplots()
    plot_multiomic_dotplot(cdf, sdf, sig_mask_df=sig, ax=host_ax, title="Panel B")
    plt.close(host_fig)


def test_sullivan_measured_plasma_two_sample(tmp_path):
    """Verify matched TIF-vs-plasma Excel parsing without requiring external raw files."""
    import openpyxl
    from moth_omics.core.tabular_omics import load_sullivan_tif_excels

    xlsx_path = tmp_path / "synthetic_sullivan_fig2.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 2 source data 1"
    ws.append([None, None, "Metabolite concentrations (µM)", None, None, None])
    ws.append(["Sample", "Sample type", "Glucose", "Lactate", "Hypoxanthine", "Xanthine"])

    tif_glucose = [4020.0, 4150.0, 4280.0, 4350.0, 4410.0, 4520.0, 4600.0]
    for idx, glc_val in enumerate(tif_glucose, start=1):
        ws.append([
            f"M{idx}_TIF",
            "Autochthonous PDAC TIF",
            glc_val,
            3700.0 + idx * 30.0,
            108.0 + idx * 2.0,
            23.0 + idx * 0.4,
        ])

    ws.append([None, None, None, None, None, None])

    plasma_glucose = [
        7820.0, 7910.0, 7980.0, 8040.0, 8090.0, 8130.0,
        8170.0, 8210.0, 8240.0, 8280.0, 8320.0, 8360.0,
        8400.0, 8450.0, 8490.0, 8530.0, 8570.0, 8600.0,
    ]
    for idx, glc_val in enumerate(plasma_glucose, start=1):
        ws.append([
            f"P{idx}_Plasma",
            "plasma",
            glc_val,
            5100.0 + idx * 15.0,
            26.0 + idx * 0.3,
            10.5 + idx * 0.1,
        ])
    wb.save(xlsx_path)

    _, summ = load_sullivan_tif_excels([xlsx_path])
    glc = summ[summ["metabolite"] == "Glucose"].iloc[0]
    assert glc["plasma_source"] == "measured_matched"
    assert int(glc["n_plasma"]) == 18
    assert int(glc["n_samples"]) == 7
    assert float(glc["welch_p_value"]) < 0.05
