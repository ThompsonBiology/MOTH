"""Tests for Glass-Box reproduce_analysis.py script execution and ZIP bundle."""

from __future__ import annotations

import subprocess
import sys
import zipfile

from moth_omics.core.codegen import (
    build_reproducibility_bundle,
    generate_manifest_json,
    generate_reproduce_script,
)
from moth_omics.core.hypothesis import get_preset_cards
from moth_omics.paths import get_cache_dir


def test_generated_reproduce_script_executes_cleanly(tmp_path, require_network):
    # The manifest below sets source_type "metabolomics_workbench", so the
    # generated script fetches from www.metabolomicsworkbench.org — not from
    # NCBI. Guarding the wrong host let this run on a machine that could not
    # reach the service, and the failure looked like a defect in the generated
    # script rather than an unreachable dependency.
    require_network("www.metabolomicsworkbench.org")
    card = get_preset_cards()["CS1_PDAC"]
    cache_dir = get_cache_dir()
    manifest = generate_manifest_json(
        card,
        {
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
            }
        },
    )
    script_src = generate_reproduce_script(manifest)
    script_path = tmp_path / "reproduce_analysis.py"
    script_path.write_text(script_src, encoding="utf-8")

    bundle_path = tmp_path / "bundle.zip"
    build_reproducibility_bundle(bundle_path, manifest)
    with zipfile.ZipFile(bundle_path, "r") as zf:
        names = set(zf.namelist())
        assert "hypothesis_manifest.json" in names
        assert "reproduce_analysis.py" in names

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    # Whole-matrix FDR hits are descriptive context only and do not flip CS1_PDAC H1 to Supported.
    assert "Overall Hypothesis Verdict: Inconclusive" in proc.stdout
    out_dir = tmp_path / "moth_reproduced_outputs"
    assert (out_dir / "module3_differential_metabolites.csv").exists()
    assert (out_dir / "module3_pca.png").exists()
    assert (out_dir / "module3_volcano.png").exists()
    assert (out_dir / "evidence_scorecard.json").exists()


def test_local_multi_modal_zip_reproduces_offline(tmp_path):
    from moth_omics.core.cross_modal import generate_synthetic_demo_bundle
    from moth_omics.core.hypothesis import make_blank_card
    from moth_omics.core.tabular_omics import parse_omics_table, preprocess_matrix
    from moth_omics.core.transcriptomics import run_bulk_rnaseq_de

    demo = generate_synthetic_demo_bundle(seed=42)
    rna_counts = demo["rna_counts_df"]
    met_vendor = demo["met_vendor_df"]
    meta_df = demo["metadata_df"]

    _, log_expr = run_bulk_rnaseq_de(rna_counts, meta_df, "Condition", "Treated", "Control")
    met_mat, _, _ = parse_omics_table(met_vendor, orientation="features_as_rows")
    met_log = preprocess_matrix(met_mat, impute="half_min", log2=True, scaling="none")

    card = make_blank_card()
    manifest = generate_manifest_json(
        card,
        {
            "module1_transcriptomics": {
                "source_type": "bulk_table",
                "path": "inputs/rna_counts.csv",
                "meta_path": "inputs/metadata.csv",
                "group_col": "Condition",
                "group_a": "Treated",
                "group_b": "Control",
                "two_factor": {
                    "factor_a_col": "Condition",
                    "factor_a_pos": "Treated",
                    "factor_b_col": "Genotype",
                    "factor_b_pos": "Mutant",
                },
            },
            "module3_tabular_omics": {
                "source_type": "local_table",
                "path": "inputs/met_vendor.csv",
                "meta_path": "inputs/metadata.csv",
                "orientation": "features_as_rows",
                "organism_context": "plant",
                "assay_type": "lcms",
                "run_qc": True,
                "filter_qc_pass": True,
                "group_col": "Condition",
                "group_a": "Treated",
                "group_b": "Control",
            },
            "module5_cross_modal": {
                "mode": "paired",
                "method": "spearman",
                "rna_matrix_path": "inputs/paired_rna.csv",
                "met_matrix_path": "inputs/paired_met.csv",
            },
        },
    )
    extra = {
        "inputs/rna_counts.csv": rna_counts.to_csv(index=True).encode("utf-8"),
        "inputs/met_vendor.csv": met_vendor.to_csv(index=False).encode("utf-8"),
        "inputs/metadata.csv": meta_df.to_csv(index=True).encode("utf-8"),
        "inputs/paired_rna.csv": log_expr.T.to_csv(index=True).encode("utf-8"),
        "inputs/paired_met.csv": met_log.to_csv(index=True).encode("utf-8"),
    }
    zip_path = tmp_path / "offline_bundle.zip"
    build_reproducibility_bundle(zip_path, manifest, extra_files=extra)

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    subprocess.run([sys.executable, "reproduce_analysis.py"], cwd=str(extract_dir), check=True)
    out_dir = extract_dir / "moth_reproduced_outputs"
    assert (out_dir / "module1_bulk_de.csv").exists()
    assert (out_dir / "module1_two_factor_ols.csv").exists()
    assert (out_dir / "module3_qc_audit.csv").exists()
    assert (out_dir / "module3_differential_features.csv").exists()
    assert (out_dir / "module5_cross_modal_correlation.csv").exists()
    assert (out_dir / "evidence_scorecard.json").exists()


def test_generated_script_is_valid_in_every_module_mode():
    """Every branch of the generated script, not
    only the ones a test happens to execute, must compile and refer only to
    names that exist. The scoring rewrite changed every branch; the offline
    test above runs two of them."""
    import ast

    from pyflakes.api import check
    from pyflakes.reporter import Reporter
    import io

    card = get_preset_cards()["CS1_PDAC"]
    manifest = generate_manifest_json(card, {
        "module1_transcriptomics": {"source_type": "bulk_table", "path": "x.csv",
                                    "group_col": "g", "group_a": "a", "group_b": "b"},
        "module2_spatial_msi": {"mode": "generic_imzml", "slices": [{"sample_id": "s"}],
                                "target_ion_names": ["T"], "ref_ion_names": ["R"]},
        "module3_tabular_omics": {"source_type": "local_table", "path": "y.csv"},
        "module5_cross_modal": {"mode": "paired", "rna_matrix_path": "r.csv",
                                "met_matrix_path": "m.csv"},
    })
    script = generate_reproduce_script(manifest)
    ast.parse(script)

    out, err = io.StringIO(), io.StringIO()
    check(script, "reproduce_analysis.py", Reporter(out, err))
    problems = [l for l in out.getvalue().splitlines()
                if "undefined name" in l or "referenced before assignment" in l]
    assert not problems, "\n".join(problems)

    # The branches the manifest above does not select are still in the text,
    # because the generator writes each module's if/elif chain whole.
    for needle in ("score_transcriptomics_against_card", "score_spatial_cohort_against_card",
                   "score_metabolite_targets_against_card", "Islet_Death_Starved_vs_Unstarved",
                   "context_item"):
        assert needle in script, needle
    for banned in (".min())", "abs().max()", "dir_ok", "dir_sp"):
        assert banned not in script, banned


def test_dotplot_600dpi_png_and_svg_export():
    """Verify DotPlot export produces valid 600 DPI PNG and vector SVG bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from moth_omics.core.codegen import figure_to_png_bytes, figure_to_svg_bytes
    from moth_omics.core.transcriptomics import plot_multiomic_dotplot

    color_df = pd.DataFrame(
        {"G1": [1.2, -0.8], "G2": [-0.5, 1.4]},
        index=["Control", "Treated"],
    )
    size_df = pd.DataFrame(
        {"G1": [80.0, 40.0], "G2": [25.0, 95.0]},
        index=["Control", "Treated"],
    )
    fig = plot_multiomic_dotplot(color_df, size_df, title="SVG Export Check")
    png_bytes = figure_to_png_bytes(fig, dpi=600)
    svg_bytes = figure_to_svg_bytes(fig)
    plt.close(fig)

    assert png_bytes.startswith(b"\x89PNG")
    assert b"<svg" in svg_bytes
    assert b"</svg>" in svg_bytes
