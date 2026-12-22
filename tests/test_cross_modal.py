"""Tests for cross-modal paired correlation, unpaired pathway concordance, demo bundle, and UI smoke test."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from moth_omics.core.cross_modal import (
    generate_synthetic_demo_bundle,
    plot_cross_modal_correlation_heatmap,
    plot_paired_scatter,
    plot_unpaired_concordance_quadrant,
    run_paired_cross_modal_correlation,
    run_unpaired_pathway_concordance,
)
from moth_omics.core.tabular_omics import preprocess_matrix


def test_paired_cross_modal_correlation_and_plots():
    rng = np.random.default_rng(12)
    samples = [f"S{i:02d}" for i in range(10)]
    x = np.linspace(1.0, 10.0, 10)
    rna_df = pd.DataFrame(
        {
            "HK2": x + rng.normal(0.0, 0.2, 10),
            "HMGCR": -x + rng.normal(0.0, 0.2, 10),
            "NOISE_G": rng.normal(5.0, 1.0, 10),
        },
        index=samples,
    )
    met_df = pd.DataFrame(
        {
            "Lactate": 2.0 * x + rng.normal(0.0, 0.3, 10),
            "Parthenolide": 15.0 - 1.5 * x + rng.normal(0.0, 0.3, 10),
            "NOISE_M": rng.normal(10.0, 1.0, 10),
        },
        index=samples,
    )
    meta_df = pd.DataFrame({"Condition": ["Ctrl"] * 5 + ["Trt"] * 5}, index=samples)

    corr_df = run_paired_cross_modal_correlation(rna_df, met_df, method="spearman", top_rna=10, top_met=10)
    assert not corr_df.empty
    hk_lac = corr_df[(corr_df["gene"] == "HK2") & (corr_df["metabolite"] == "Lactate")].iloc[0]
    assert hk_lac["r"] > 0.85
    assert hk_lac["fdr"] < 0.05

    hm_fig = plot_cross_modal_correlation_heatmap(corr_df)
    sc_fig = plot_paired_scatter(rna_df, met_df, "HK2", "Lactate", metadata_df=meta_df, group_col="Condition")
    plt.close(hm_fig)
    plt.close(sc_fig)

    with pytest.raises(ValueError, match="overlapping"):
        run_paired_cross_modal_correlation(rna_df.iloc[:2], met_df.iloc[2:])


def test_unpaired_pathway_concordance():
    rna_de = pd.DataFrame(
        {
            "gene": ["HK2", "LDHA", "HMGCR", "GPPS"],
            "log2fc": [2.1, 1.8, -1.7, -1.9],
            "padj": [1e-4, 2e-4, 3e-4, 1e-4],
        }
    )
    met_de = pd.DataFrame(
        {
            "feature": ["Lactate", "Pyruvate", "Parthenolide", "Squalene", "Aluminum sulfate"],
            "log2fc": [1.9, 1.3, -1.6, -1.4, 2.5],
            "fdr_q_value": [1e-3, 4e-3, 2e-3, 5e-3, 1e-2],
        }
    )
    conc_df = run_unpaired_pathway_concordance(rna_de, met_de).set_index("pathway")
    assert conc_df.loc["Glycolysis & Lactate Axis", "concordance"] == "Concordant Up"
    assert conc_df.loc["MVA / Terpenoid & Sterol", "concordance"] == "Concordant Down"
    # Verify short lipid tokens do not false-match 'sulfate'
    if "Fatty Acid & Lipid Remodeling" in conc_df.index:
        assert conc_df.loc["Fatty Acid & Lipid Remodeling", "n_metabolites"] == 0

    q_fig = plot_unpaired_concordance_quadrant(conc_df.reset_index())
    plt.close(q_fig)


def test_demo_bundle_and_streamlit_apptest():
    demo = generate_synthetic_demo_bundle(seed=42)
    assert demo["rna_counts_df"].shape == (80, 12)
    assert demo["met_vendor_df"].shape[0] == 45
    assert demo["msi_cube"].pos_shape == (24, 24)

    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "moth_omics" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception

    demo_btns = [b for b in at.button if b.key == "btn_load_demo"]
    assert len(demo_btns) == 1
    demo_btns[0].click().run()
    assert not at.exception
    assert at.session_state["demo_loaded"] is True
    assert len(at.session_state["evidence_map"]) >= 4

    ms_btns = [b for b in at.button if b.key == "btn_run_ms_stats"]
    assert len(ms_btns) == 1
    ms_btns[0].click().run()
    assert not at.exception
    assert "module3_pca" in at.session_state["figures"]
    assert "module3_volcano" in at.session_state["figures"]

    cm_paired = [b for b in at.button if b.key == "btn_run_cm_paired"]
    assert len(cm_paired) == 1
    cm_paired[0].click().run()
    assert not at.exception
    assert "module1_bulk_signature_dotplot" in at.session_state["figures"]
