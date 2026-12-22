"""Tests for spatial MSI statistics, generic gating, and PDAC H2 spatial audit."""

from __future__ import annotations

import numpy as np
import pytest

from moth_omics.core.spatial_msi import (
    SpatialIonCube,
    compute_morans_i,
    run_cohort_spatial_stats,
    run_generic_bivariate_msi,
    run_pdac_h2_spatial_audit,
    spatial_block_permutation_test,
)


def test_morans_i_clustered_vs_random():
    rng = np.random.default_rng(123)
    mask = np.ones((24, 24), dtype=bool)
    clustered = np.zeros((24, 24), dtype=float)
    clustered[:12, :] = 10.0
    clustered[12:, :] = 1.0
    res_clust = compute_morans_i(clustered, mask, n_permutations=99, seed=7)
    assert 0.7 < res_clust["morans_i"] <= 1.05
    assert res_clust["p_value"] <= 0.05

    noise = rng.normal(size=(24, 24))
    res_noise = compute_morans_i(noise, mask, n_permutations=99, seed=7)
    assert abs(res_noise["morans_i"]) < 0.2

    # Sparse irregular grid with isolated islands and variable boundary degrees must remain bounded
    sparse_mask = np.zeros((30, 30), dtype=bool)
    sparse_mask[2:14:2, 2:14] = True
    sparse_mask[4:12, 4:10] = True
    sparse_mask[25, 25] = True  # isolated pixel (degree 0)
    sparse_vals = np.zeros((30, 30), dtype=float)
    sparse_vals[4:9, 4:10] = 50.0
    sparse_vals[25, 25] = 999.0
    res_sparse = compute_morans_i(sparse_vals, sparse_mask, n_permutations=99, seed=7)
    assert -1.05 <= res_sparse["morans_i"] <= 1.05


def test_spatial_block_permutation_detects_patch_association():
    h, w = 32, 32
    tissue = np.ones((h, w), dtype=bool)
    eval_mask = np.ones((h, w), dtype=bool)
    zone = np.zeros((h, w), dtype=bool)
    zone[:16, :16] = True
    zone[16:, 16:] = True
    outcome = zone.copy()
    res = spatial_block_permutation_test(
        binary_outcome_2d=outcome,
        binary_zone_2d=zone,
        eval_mask_2d=eval_mask,
        tissue_mask_2d=tissue,
        block_size=8,
        n_permutations=199,
        seed=42,
    )
    assert res["obs_diff"] == pytest.approx(1.0)
    assert res["p_two_sided"] < 0.15


def test_generic_bivariate_msi_compartment_segregation():
    h, w = 24, 24
    yy, xx = np.mgrid[0:h, 0:w]
    target = np.exp(-((yy - 6) ** 2 + (xx - 6) ** 2) / 10.0) * 100.0
    ref = np.exp(-((yy - 18) ** 2 + (xx - 18) ** 2) / 10.0) * 100.0
    cube = SpatialIonCube(
        sample_id="synth_leaf",
        source="synthetic",
        pos_shape=(h, w),
        neg_shape=(h, w),
        ions={"Cardenolide": target, "Pheophytin": ref},
        polarities={"Cardenolide": "pos", "Pheophytin": "pos"},
        target_mzs={"Cardenolide": 571.23, "Pheophytin": 871.57},
    )
    out = run_generic_bivariate_msi(
        cube,
        target_ion_names=["Cardenolide"],
        ref_ion_names=["Pheophytin"],
        block_size=6,
        n_permutations=99,
    )
    st = out["stats"]
    assert st["Compartment_Enrichment_Ratio"] > 2.0
    assert st["Spatial_Spearman_R"] < 0.0
    assert st["Moran_Target_I"] > 0.5


def test_run_cohort_spatial_stats_treatment_regex():
    import pandas as pd

    df = pd.DataFrame(
        {
            "Sample": ["T2", "T4", "T3", "T10"],
            "Treatment": [
                "Untreated (Patient 1)",
                "Untreated (Patient 3)",
                "Neoadjuvant Treated (Patient 2)",
                "Neoadjuvant Treated (Patient 5)",
            ],
            "Surviving_pct": [80.0, 70.0, 50.0, 60.0],
            "Senescent_pct": [10.0, 10.0, 20.0, 20.0],
            "Necrotic_pct": [10.0, 20.0, 30.0, 20.0],
            "Dead_Pct_Starved": [25.0, 15.0, 30.0, 20.0],
            "Dead_Pct_Unstarved": [20.0, 38.0, 40.0, 54.0],
        }
    )
    out = run_cohort_spatial_stats(df)
    assert out["surv_untreated_mean"] == pytest.approx(75.0)
    assert out["surv_treated_mean"] == pytest.approx(55.0)
    assert out["nec_untreated_mean"] == pytest.approx(15.0)
    assert out["nec_treated_mean"] == pytest.approx(25.0)


def test_run_pdac_h2_spatial_audit():
    shp = (30, 30)
    tissue = np.ones(shp, dtype=bool)
    surv = np.zeros(shp, dtype=bool)
    sen = np.zeros(shp, dtype=bool)
    nec = np.zeros(shp, dtype=bool)
    surv[2:6, 2:14] = True
    sen[6:10, 2:14] = True
    nec[10:14, 2:14] = True
    vasc = np.zeros(shp, dtype=bool)
    vasc[16:26, 12:28] = True  # 160 px (>15% of 900) so q85 locks cleanly to vasc

    lpc = np.ones(shp, dtype=float)
    lpc[nec] = 10.0  # top 33% of islet -> >= q75
    hypox_n = np.full(shp, 10.0, dtype=float)
    hypox_n[nec] = 30.0
    cer = np.full(shp, 10.0, dtype=float)
    cer[nec] = 2.0
    dop = np.ones(shp, dtype=float)
    dop[vasc] = 100.0

    glc_norm = np.full(shp, 0.8, dtype=float)
    glc_norm[:, :15] = 0.1

    ions = {
        "LPC_20_3": lpc,
        "Hypoxanthine_neg": hypox_n,
        "Hypoxanthine": np.ones(shp, dtype=float),
        "Taurine": np.ones(shp, dtype=float),
        "Ceramide_d34_1": cer,
        "Lactate": np.ones(shp, dtype=float),
        "Glucose": np.ones(shp, dtype=float),
        "Palmitate": np.ones(shp, dtype=float),
        "Linoleate": np.ones(shp, dtype=float),
        "Oleate": np.ones(shp, dtype=float),
        "Arachidonate": np.ones(shp, dtype=float),
        "Dopamine": dop,
    }
    cube = SpatialIonCube(
        sample_id="SYN_AUDIT",
        source="synthetic",
        pos_shape=shp,
        neg_shape=shp,
        ions=ions,
        polarities={
            k: ("neg" if k in ("Hypoxanthine_neg", "Lactate", "Glucose", "Palmitate", "Linoleate", "Oleate", "Arachidonate") else "pos")
            for k in ions
        },
        target_mzs={k: 500.0 for k in ions},
        tic_pos=np.ones(shp, dtype=float),
        tic_neg=np.ones(shp, dtype=float),
    )
    pdac_res = {
        "arrays": {
            "surviving_islet_mask": surv,
            "senescent_mask": sen,
            "endocrine_graveyard_mask": nec,
            "tissue_mask": tissue,
            "vascular_mask": vasc,
            "glc_norm_full": glc_norm,
        },
        "stats": {"Dead_Pct_Starved": 20.0, "Dead_Pct_Unstarved": 40.0},
    }
    audit = run_pdac_h2_spatial_audit(cube, pdac_res)
    assert audit["hypoxN_in_hiLPC_fc"] == pytest.approx(3.0)
    assert audit["cer_in_hiLPC_fc"] == pytest.approx(0.2)
    assert audit["dop_in_heme_pct"] > 50.0
    assert audit["dop_vs_SM_jaccard"] < 0.3


def test_discover_imzml_files_and_generic_cohort_stats(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from moth_omics.core.cross_modal import generate_synthetic_demo_bundle
    from moth_omics.core.spatial_msi import (
        discover_imzml_files,
        plot_generic_spatial_panel,
        run_generic_bivariate_msi,
        run_generic_cohort_spatial_stats,
    )

    grp_a = tmp_path / "Control"
    grp_b = tmp_path / "Treated"
    grp_a.mkdir()
    grp_b.mkdir()
    (grp_a / "S1_pos.imzML").write_text("dummy", encoding="utf-8")
    (grp_a / "S1_neg.imzML").write_text("dummy", encoding="utf-8")
    (grp_b / "S2_pos.imzML").write_text("dummy", encoding="utf-8")

    disc = discover_imzml_files(tmp_path).set_index("sample_id")
    assert len(disc) == 2
    assert bool(disc.loc["S1", "has_dual_polarity"]) is True
    assert bool(disc.loc["S2", "has_dual_polarity"]) is False
    assert disc.loc["S2", "group"] == "Treated"

    cohort_df = pd.DataFrame(
        {
            "Sample": ["C1", "C2", "C3", "T1", "T2", "T3"],
            "Group": ["Ctrl", "Ctrl", "Ctrl", "Trt", "Trt", "Trt"],
            "Pct_HighTarget_in_LowRef": [60.0, 62.0, 65.0, 75.0, 78.0, 80.0],
            "Pct_HighTarget_in_HighRef": [10.0, 11.0, 12.0, 8.0, 9.5, 11.0],
            "Compartment_Enrichment_Ratio": [3.0, 3.1, 3.2, 6.5, 6.7, 6.9],
            "Spatial_Spearman_R": [-0.30, -0.32, -0.35, -0.50, -0.52, -0.55],
        }
    )
    st_sum = run_generic_cohort_spatial_stats(cohort_df, group_col="Group")
    assert st_sum["paired_t_p"] < 0.01
    assert st_sum["between_group_t_p"] < 0.01

    demo = generate_synthetic_demo_bundle(seed=42)
    res = run_generic_bivariate_msi(demo["msi_cube"], ["Target_Ion"], ["Reference_Ion"], x_gate=0.4, y_gate=0.6)
    fig = plot_generic_spatial_panel(res, x_label="Ref", y_label="Target", x_gate=0.4, y_gate=0.6)
    assert fig.axes[1].get_title().startswith("Reference Zone")
    plt.close(fig)
