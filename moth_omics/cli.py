"""CLI entrypoints for MOTH (moth-ui and moth-run)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from moth_omics.core.hypothesis import EvidenceItem, get_preset_cards, summarize_scorecard
from moth_omics.core.scoring import (
    context_item,
    differential_results_by_name,
    score_metabolite_targets_against_card,
)
from moth_omics.core.tabular_omics import (
    fetch_metabolomics_workbench_analysis,
    plot_pca,
    plot_volcano,
    preprocess_matrix,
    run_differential_metabolites,
    run_multigroup_anova,
    run_pca,
)
from moth_omics.core.codegen import build_reproducibility_bundle, generate_manifest_json
from moth_omics.paths import get_cache_dir, get_repo_root


def launch_ui() -> None:
    """Launch the MOTH Streamlit web application."""
    app_path = Path(__file__).resolve().parent / "app.py"
    extra_args = list(sys.argv[1:])
    if not Path("/.dockerenv").exists() and not any(
        arg.startswith("--server.headless") for arg in extra_args
    ):
        extra_args = ["--server.headless=false", *extra_args]
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), *extra_args]
    raise SystemExit(subprocess.call(cmd))


def _run_cs1_plasma_cli(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    card = get_preset_cards()["CS1_PDAC"]
    cache_dir = get_cache_dir(create=True)
    matrix_df, meta_df, qc_cv = fetch_metabolomics_workbench_analysis(
        "AN008060", "ST004767", cache_dir=cache_dir
    )
    bio_mask = meta_df["Disease Status"].astype(str) != "QC"
    mat_bio = matrix_df.loc[bio_mask]
    meta_bio = meta_df.loc[bio_mask]
    scaled = preprocess_matrix(mat_bio, impute="half_min", log2=True, scaling="pareto")
    scores_df, var_ratio, _ = run_pca(scaled)
    diff_df = run_differential_metabolites(
        mat_bio,
        meta_bio,
        group_col="Disease Status",
        group_a="Pancreatic adenocarcinoma",
        group_b="CONTROL",
    )
    anova_df = run_multigroup_anova(mat_bio, meta_bio, group_col="Disease Status")
    diff_df.to_csv(out_dir / "cs1_st004767_pdac_vs_ctrl.csv", index=False)
    anova_df.to_csv(out_dir / "cs1_st004767_anova.csv", index=False)

    fig_pca = plot_pca(scores_df, var_ratio, meta_bio, "Disease Status", title="ST004767 Human PDAC Plasma PCA")
    fig_vol = plot_volcano(diff_df, title="PDAC vs Control Plasma Metabolites (ST004767)")

    sig_n = int((diff_df["fdr_q_value"] < 0.05).sum()) if not diff_df.empty else 0
    # Each declared metabolite target is scored on
    # its own, with its sign kept, instead of one item carrying the whole
    # matrix's smallest q and largest |Cohen's d|. That pair described the most
    # extreme metabolite anywhere in the assay, not the card's prediction.
    _target_names = [
        str(t.get("name") or t.get("compound") or t.get("mz") or "unnamed")
        for t in (card.metabolite_targets or [])
    ]
    ev = list(score_metabolite_targets_against_card(
        card,
        differential_results_by_name(diff_df, _target_names),
        whole_set_summary=f"{sig_n}/{mat_bio.shape[1]} metabolites FDR<0.05",
    ))
    ev.append(context_item(
        "Bulk Metabolomics",
        f"{sig_n}/{mat_bio.shape[1]} metabolites FDR<0.05; "
        f"median QC CV={float(qc_cv.median()):.1f}%",
        "Descriptive only. A count of significant metabolites across the whole "
        "assay is not a test of H1, which names specific targets.",
    ))
    scorecard = summarize_scorecard(card, ev)
    manifest = generate_manifest_json(
        card,
        {
            "module3_tabular_omics": {
                "source_type": "metabolomics_workbench",
                "study_id": "ST004767",
                "analysis_id": "AN008060",
                "impute": "half_min",
                "log2": True,
                "scaling": "pareto",
                "group_col": "Disease Status",
                "group_a": "Pancreatic adenocarcinoma",
                "group_b": "CONTROL",
            }
        },
        scorecard=scorecard,
    )
    build_reproducibility_bundle(
        out_dir / "cs1_plasma_reproducibility_bundle.zip",
        manifest,
        figures={"cs1_plasma_pca": fig_pca, "cs1_plasma_volcano": fig_vol},
        tables={"pdac_vs_ctrl": diff_df, "status_anova": anova_df},
    )
    print(json.dumps({"study": "CS1_PDAC_ST004767", "median_qc_cv": float(qc_cv.median()), "scorecard": scorecard.to_dict()}, indent=2))


def _run_repo_script(script_name: str) -> None:
    script_path = get_repo_root() / "scripts" / script_name
    if not script_path.exists():
        raise FileNotFoundError(
            f"Benchmark script not found at {script_path}. Run from a source checkout of moth-omics."
        )
    raise SystemExit(subprocess.call([sys.executable, str(script_path)]))


def main() -> None:
    """Run bundled MOTH case studies or verify environment from CLI."""
    parser = argparse.ArgumentParser(description="MOTH multi-omics CLI runner")
    parser.add_argument(
        "--case-study",
        choices=["verify", "1-plasma", "2a-lettuce", "2b-guayule"],
        default="verify",
        help="Case study preset to execute via CLI (default: verify)",
    )
    parser.add_argument("--output-dir", default="results/cli_run", help="Output directory (used by 1-plasma)")
    # The one step that needs the network. Run it
    # once, while Metabolomics Workbench is reachable, and the frozen copy
    # travels with the package and with every bundle it generates.
    parser.add_argument(
        "--capture-dataset", metavar="ST_ACCESSION", default=None,
        help="Freeze a Metabolomics Workbench study into the package (e.g. ST004767)",
    )
    parser.add_argument(
        "--analysis", metavar="AN_ACCESSION", default=None,
        help="Analysis to include with --capture-dataset (e.g. AN008060)",
    )
    parser.add_argument(
        "--check-dataset", metavar="ST_ACCESSION", default=None,
        help="Verify a frozen snapshot against its recorded hashes and exit",
    )
    args = parser.parse_args()

    if args.check_dataset:
        from moth_omics.core.datasets import verify_snapshot, snapshot_dir_for, SnapshotError
        acc = args.check_dataset.strip().upper()
        try:
            src = verify_snapshot(acc)
        except SnapshotError as exc:
            print(f"FAILED: {exc}")
            raise SystemExit(1)
        print(f"Snapshot {acc} verifies.")
        print(f"  Location    {snapshot_dir_for(acc)}")
        print(f"  Captured    {src.get('captured_utc')}")
        for name, meta in src.get("files", {}).items():
            print(f"  {name}  {meta['bytes']:,} bytes  sha256 {meta['sha256'][:16]}")
        return

    if args.capture_dataset:
        from moth_omics.core.datasets import capture_workbench_snapshot
        acc = args.capture_dataset.strip().upper()
        print(f"Fetching {acc}" + (f" (analysis {args.analysis})" if args.analysis else "")
              + " from Metabolomics Workbench ...")
        try:
            dest = capture_workbench_snapshot(acc, args.analysis)
        except Exception as exc:
            print(f"Capture failed: {type(exc).__name__}: {exc}")
            print("The service may be unreachable. Nothing was written; try again later.")
            raise SystemExit(1)
        print(f"Frozen into {dest}")
        print("From now on this analysis reproduces without a network call.")
        print("Commit the snapshot, then re-run: python scripts/verify_release.py --write-manifest")
        return

    if args.case_study == "1-plasma":
        _run_cs1_plasma_cli(Path(args.output_dir))
    elif args.case_study == "2a-lettuce":
        _run_repo_script("run_case_study_2a_lactuca.py")
    elif args.case_study == "2b-guayule":
        _run_repo_script("run_case_study_2b_guayule.py")
    else:
        presets = list(get_preset_cards().keys())
        print(f"moth-omics CLI ready. Available Hypothesis Card presets: {presets}")


if __name__ == "__main__":
    main()
