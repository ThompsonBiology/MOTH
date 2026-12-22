"""Case Study 2B Runner: Guayule Bark Parenchyma Under Drought (Phan & Abdel-Haleem 2026 + Nelson et al. 2019)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
import pandas as pd
import requests
from scipy import stats

from moth_omics import configure_ssl
from moth_omics.paths import get_data_dir, get_repo_root
from moth_omics.core.codegen import build_reproducibility_bundle, generate_manifest_json
from moth_omics.core.design import card_fingerprint
from moth_omics.core.hypothesis import (
    EvidenceItem,
    HypothesisCard,
    get_preset_cards,
    score_against_card,
    summarize_scorecard,
)
from moth_omics.core.tabular_omics import (
    audit_ms2_annotations,
    preprocess_matrix,
    run_differential_metabolites,
    run_pca,
)
from moth_omics.core.transcriptomics import run_two_factor_ols

PHAN_URL = "https://static-content.springer.com/esm/art%3A10.1007%2Fs11306-026-02487-5/MediaObjects/11306_2026_2487_MOESM3_ESM.xlsx"
NELSON_DE_URL = "https://static-content.springer.com/esm/art%3A10.1186%2Fs12870-019-2106-2/MediaObjects/12870_2019_2106_MOESM3_ESM.xlsx"
NELSON_B2G_URL = "https://static-content.springer.com/esm/art%3A10.1186%2Fs12870-019-2106-2/MediaObjects/12870_2019_2106_MOESM5_ESM.xlsx"


def _ensure_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    configure_ssl()
    resp = requests.get(url, headers={"User-Agent": "moth-omics/1.0"}, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def main() -> None:
    root = get_repo_root()
    data_dir = get_data_dir(create=True) / "cs2b_guayule"
    out_dir = root / "results" / "cs2b_guayule"
    out_dir.mkdir(parents=True, exist_ok=True)

    card = get_preset_cards()["CS2B_GUAYULE_DROUGHT"]

    phan_xlsx = _ensure_file(PHAN_URL, data_dir / "phan_lcms.xlsx")
    nelson_de_xlsx = _ensure_file(NELSON_DE_URL, data_dir / "nelson_de.xlsx")
    nelson_b2g_xlsx = _ensure_file(NELSON_B2G_URL, data_dir / "nelson_b2g.xlsx")

    # 1. Load Phan & Abdel-Haleem (2026) 2x2 factorial Guayule metabolomics matrix (1,927 features x 12 samples)
    df_raw = pd.read_excel(phan_xlsx, sheet_name="sum table")
    df_raw["Compound_name"] = df_raw["Compound_name"].fillna("Unknown").astype(str)
    df_raw["Compound_ID"] = df_raw["Compound_ID"].fillna("NA").astype(str)
    df_raw["feat_id"] = [f"{int(r.No)}_{r.Compound_ID}" for r in df_raw.itertuples()]

    sample_cols = [c for c in df_raw.columns if c.startswith(("DR_", "IR_"))]
    meta_lcms = pd.DataFrame(
        [
            {
                "sample_id": c,
                "treatment": c.split("_")[0],
                "cultivar": c.split("_")[1].split("-")[0],
                "group": f"{c.split('_')[0]}_{c.split('_')[1].split('-')[0]}",
            }
            for c in sample_cols
        ]
    ).set_index("sample_id", drop=False)

    # 2. H0 MS2 & Xenobiotic Filter Audit
    aud = audit_ms2_annotations(
        df_raw,
        name_col="Compound_name",
        mzcloud_col="mzCloud Best Match (Thermo)",
        frag_col="Fragmentation Score (QI)",
        ppm_col="Delta(ppm)",
    )
    df_meta_aud = pd.concat(
        [
            df_raw[
                [
                    "feat_id",
                    "No",
                    "Compound_ID",
                    "Compound_name",
                    "Formula",
                    "m/z",
                    "Delta(ppm)",
                    "Fragmentation Score (QI)",
                    "mzCloud Best Match (Thermo)",
                ]
            ],
            aud,
        ],
        axis=1,
    )
    xeno_df = df_meta_aud[df_meta_aud["xenobiotic_flag"]].copy()
    xeno_df.to_csv(out_dir / "cs2b_xenobiotics_filtered.csv", index=False)

    ms2_all_ids = df_meta_aud.loc[df_meta_aud["ms2_verified"], "feat_id"].tolist()
    ms2_clean_ids = df_meta_aud.loc[
        df_meta_aud["ms2_verified"] & (~df_meta_aud["xenobiotic_flag"]), "feat_id"
    ].tolist()

    # Sample x Feature raw abundance matrix
    mat_samp_feat = df_raw.set_index("feat_id")[sample_cols].astype(float).T

    # 3. PCA on Full (1,927) and MS2-clean matrices (Pareto-scaled log2)
    scaled_full = preprocess_matrix(mat_samp_feat, impute="half_min", log2=True, scaling="pareto")
    scores_full, vr_full, _ = run_pca(scaled_full, n_components=2)
    scores_full = scores_full.join(meta_lcms)

    scaled_ms2 = preprocess_matrix(mat_samp_feat[ms2_clean_ids], impute="half_min", log2=True, scaling="pareto")
    scores_ms2, vr_ms2, _ = run_pca(scaled_ms2, n_components=2)
    scores_ms2 = scores_ms2.join(meta_lcms)
    scores_ms2.to_csv(out_dir / "cs2b_ms2_pca_scores.csv", index=True)

    # 4. Two-Factor OLS on unscaled log2 intensities (additive main effects + interaction model)
    log_feat_samp = preprocess_matrix(mat_samp_feat, impute="half_min", log2=True, scaling="none").T
    ols_add_full = run_two_factor_ols(
        log_feat_samp, meta_lcms, "treatment", "DR", "cultivar", "CAL2", include_interaction=False
    )
    ols_int_full = run_two_factor_ols(
        log_feat_samp, meta_lcms, "treatment", "DR", "cultivar", "CAL2", include_interaction=True
    )

    ols_add_ms2 = run_two_factor_ols(
        log_feat_samp.loc[ms2_clean_ids], meta_lcms, "treatment", "DR", "cultivar", "CAL2", include_interaction=False
    )
    ols_int_ms2 = run_two_factor_ols(
        log_feat_samp.loc[ms2_clean_ids], meta_lcms, "treatment", "DR", "cultivar", "CAL2", include_interaction=True
    )

    ols_merged_ms2 = (
        ols_add_ms2.rename(
            columns={
                "beta_a": "add_beta_drought",
                "p_a": "add_p_drought",
                "fdr_a": "add_fdr_drought",
                "beta_b": "add_beta_cultivar",
                "p_b": "add_p_cultivar",
                "fdr_b": "add_fdr_cultivar",
                "r2": "add_r2",
            }
        )[["gene", "add_beta_drought", "add_p_drought", "add_fdr_drought", "add_beta_cultivar", "add_p_cultivar", "add_fdr_cultivar", "add_r2"]]
        .merge(
            ols_int_ms2[["gene", "beta_a", "fdr_a", "beta_b", "fdr_b", "beta_ab", "p_ab", "fdr_ab", "r2"]],
            on="gene",
        )
        .merge(
            df_meta_aud[["feat_id", "Compound_ID", "Compound_name", "Formula", "m/z", "Delta(ppm)", "Fragmentation Score (QI)", "mzCloud Best Match (Thermo)"]],
            left_on="gene",
            right_on="feat_id",
        )
    )

    # Per-cultivar log2FC (DR vs IR) within AZ-4 and CAL-2
    az_dr = [c for c in sample_cols if "DR_AZ4" in c]
    az_ir = [c for c in sample_cols if "IR_AZ4" in c]
    ca_dr = [c for c in sample_cols if "DR_CAL2" in c]
    ca_ir = [c for c in sample_cols if "IR_CAL2" in c]
    lfc_az = log_feat_samp.loc[ms2_clean_ids, az_dr].mean(axis=1) - log_feat_samp.loc[ms2_clean_ids, az_ir].mean(axis=1)
    lfc_ca = log_feat_samp.loc[ms2_clean_ids, ca_dr].mean(axis=1) - log_feat_samp.loc[ms2_clean_ids, ca_ir].mean(axis=1)
    ols_merged_ms2["az4_log2fc"] = ols_merged_ms2["gene"].map(lfc_az.to_dict())
    ols_merged_ms2["cal2_log2fc"] = ols_merged_ms2["gene"].map(lfc_ca.to_dict())
    ols_merged_ms2["mean_drought_log2fc"] = 0.5 * (ols_merged_ms2["az4_log2fc"] + ols_merged_ms2["cal2_log2fc"])
    ols_merged_ms2.sort_values("add_p_drought").to_csv(out_dir / "cs2b_ms2_twofactor_ols.csv", index=False)

    # Naive split-cultivar Welch check (demonstrating confounded subgroup discovery when interaction is absent)
    de_az4 = run_differential_metabolites(
        mat_samp_feat.loc[[c for c in sample_cols if "AZ4" in c], ms2_clean_ids],
        meta_lcms,
        "treatment",
        "DR",
        "IR",
        log2_for_tests=True,
    )
    de_cal2 = run_differential_metabolites(
        mat_samp_feat.loc[[c for c in sample_cols if "CAL2" in c], ms2_clean_ids],
        meta_lcms,
        "treatment",
        "DR",
        "IR",
        log2_for_tests=True,
    )
    de_pooled_dr = run_differential_metabolites(
        mat_samp_feat[ms2_clean_ids],
        meta_lcms,
        "treatment",
        "DR",
        "IR",
        log2_for_tests=True,
    )

    rho_ms2_all, p_ms2_all = stats.spearmanr(ols_merged_ms2["az4_log2fc"], ols_merged_ms2["cal2_log2fc"])
    r_ms2_all, rp_ms2_all = stats.pearsonr(ols_merged_ms2["az4_log2fc"], ols_merged_ms2["cal2_log2fc"])
    core_dr = ols_merged_ms2[ols_merged_ms2["add_fdr_drought"] < 0.05].copy()
    rho_core, p_core = stats.spearmanr(core_dr["az4_log2fc"], core_dr["cal2_log2fc"])
    r_core, rp_core = stats.pearsonr(core_dr["az4_log2fc"], core_dr["cal2_log2fc"])
    sign_agree_core = float(((core_dr["az4_log2fc"] * core_dr["cal2_log2fc"]) > 0).mean() * 100.0) if len(core_dr) > 0 else 0.0
    sign_agree_all = float(((ols_merged_ms2["az4_log2fc"] * ols_merged_ms2["cal2_log2fc"]) > 0).mean() * 100.0)

    # Conserved core & interacting metabolites summary
    inter_hits = ols_merged_ms2[ols_merged_ms2["fdr_ab"] < 0.05].sort_values("p_ab").copy()
    inter_hits.to_csv(out_dir / "cs2b_ms2_interactions_fdr05.csv", index=False)

    # Plant secondary/osmotic metabolite class directionality across MS2-clean additive Drought OLS
    class_rules = [
        ("Flavonoids / Coumarins / Phenolics", r"flavon|kaempferol|quercetin|apigenin|luteolin|naringenin|catechin|coumarin|umbellifer|caffe|ferul|chlorogenic|sinap|Moracin"),
        ("Triterpenoids / Saponins / Sterols", r"saponin|barrigenol|oleragen|amyrin|lupeol|betulin|oleanol|ursol|campest|sitosterol|stigmasterol|sterol"),
        ("Osmolytes & Amino/Organic Acids", r"^proline$|proline|betaine|pyruvic|succinic|malic|citric|raffinose|trehalose"),
        ("Lysophospholipids & Membrane Lipids", r"lysopc|lysope|lyso-"),
    ]
    class_rows: List[Dict[str, Any]] = []
    for cname, pat in class_rules:
        sub = ols_merged_ms2[ols_merged_ms2["Compound_name"].str.contains(pat, case=False, regex=True)]
        if len(sub) == 0:
            continue
        sig_sub = sub[sub["add_fdr_drought"] < 0.05]
        class_rows.append(
            {
                "class_name": cname,
                "n_ms2_clean": int(len(sub)),
                "n_drought_fdr05": int(len(sig_sub)),
                "n_cultivar_fdr05": int((sub["add_fdr_cultivar"] < 0.05).sum()),
                "n_interaction_fdr05": int((sub["fdr_ab"] < 0.05).sum()),
                "median_drought_log2fc": float(sub["add_beta_drought"].median()),
                "median_sig_drought_log2fc": float(sig_sub["add_beta_drought"].median()) if len(sig_sub) else float("nan"),
            }
        )
    class_df = pd.DataFrame(class_rows)
    class_df.to_csv(out_dir / "cs2b_metabolite_class_summary.csv", index=False)

    # 5. Nelson et al. (2019) Field Drought RNA-seq (DE_output + BLAST2GO_downregulated / upregulated)
    df_nde = pd.read_excel(nelson_de_xlsx, sheet_name="DE_output")
    n_de_total = int(len(df_nde))
    n_de_down = int((df_nde["log2FoldChange"] < 0).sum())
    n_de_up = int((df_nde["log2FoldChange"] > 0).sum())
    binom_de = stats.binomtest(n_de_down, n_de_total, p=0.5, alternative="two-sided")

    xl_b2g = pd.ExcelFile(nelson_b2g_xlsx)
    dn_b2g = pd.read_excel(xl_b2g, sheet_name="BLAST2GO_downregulated", skiprows=2).dropna(how="all")
    up_b2g = pd.read_excel(xl_b2g, sheet_name="BLAST2GO_upregulated", skiprows=2).dropna(how="all")

    def _b2g_text(sub_df: pd.DataFrame) -> pd.Series:
        return (
            sub_df["Enzyme Names"].fillna("").astype(str)
            + " "
            + sub_df["GO Names"].fillna("").astype(str)
            + " "
            + sub_df["InterPro GO Names"].fillna("").astype(str)
        ).str.lower()

    dn_txt = _b2g_text(dn_b2g)
    up_txt = _b2g_text(up_b2g)
    b2g_cats = [
        ("All Field Drought DEGs (I25 vs I100)", n_de_down, n_de_up),
        ("Osmotic / Redox / Stress", int(dn_txt.str.contains(r"proline|osmoti|heat|abscisic|dehydr|oxidoreductase|peroxidase").sum()), int(up_txt.str.contains(r"proline|osmoti|heat|abscisic|dehydr|oxidoreductase|peroxidase").sum())),
        ("Carbohydrate / Sucrose / Glycosyl", int(dn_txt.str.contains(r"sucrose|fructan|fructos|starch|cellulos|glycosyl").sum()), int(up_txt.str.contains(r"sucrose|fructan|fructos|starch|cellulos|glycosyl").sum())),
        ("Terpene / Isoprenoid / Sterol", int(dn_txt.str.contains(r"terpen|isopren|squalene|sterol|mevalon|prenyl").sum()), int(up_txt.str.contains(r"terpen|isopren|squalene|sterol|mevalon|prenyl").sum())),
    ]
    b2g_cat_df = pd.DataFrame(b2g_cats, columns=["category", "n_down", "n_up"])
    b2g_cat_df.to_csv(out_dir / "cs2b_nelson2019_b2g_categories.csv", index=False)

    # Summarize counts cleanly
    ols_counts = {
        "full_n": int(df_raw.shape[0]),
        "full_add_drought_fdr05": int((ols_add_full["fdr_a"] < 0.05).sum()),
        "full_add_cultivar_fdr05": int((ols_add_full["fdr_b"] < 0.05).sum()),
        "full_int_drought_fdr05": int((ols_int_full["fdr_a"] < 0.05).sum()),
        "full_int_cultivar_fdr05": int((ols_int_full["fdr_b"] < 0.05).sum()),
        "full_int_interaction_fdr05": int((ols_int_full["fdr_ab"] < 0.05).sum()),
        "full_int_interaction_raw_p05": int((ols_int_full["p_ab"] < 0.05).sum()),
        "ms2_clean_n": int(len(ms2_clean_ids)),
        "ms2_add_drought_fdr05": int((ols_add_ms2["fdr_a"] < 0.05).sum()),
        "ms2_add_cultivar_fdr05": int((ols_add_ms2["fdr_b"] < 0.05).sum()),
        "ms2_int_drought_fdr05": int((ols_int_ms2["fdr_a"] < 0.05).sum()),
        "ms2_int_cultivar_fdr05": int((ols_int_ms2["fdr_b"] < 0.05).sum()),
        "ms2_int_interaction_fdr05": int((ols_int_ms2["fdr_ab"] < 0.05).sum()),
        "ms2_int_interaction_raw_p05": int((ols_int_ms2["p_ab"] < 0.05).sum()),
    }

    # Key additive drought hits for reporting & Panel C annotation
    top_drought_markers = ols_merged_ms2.sort_values("add_p_drought").head(15)[
        ["feat_id", "Compound_ID", "Compound_name", "add_beta_drought", "add_p_drought", "add_fdr_drought", "az4_log2fc", "cal2_log2fc", "fdr_ab"]
    ].to_dict(orient="records")

    # 6. Build 300-DPI 4-Panel Figure 5 (Guayule Drought Multi-Omics)
    fig5 = plt.figure(figsize=(17.5, 13.0), dpi=300, facecolor="white")
    gs5 = fig5.add_gridspec(2, 2, wspace=0.28, hspace=0.36)

    # Panel A: MS2-Clean PCA (PC1 Cultivar vs PC2 Drought)
    ax5a = fig5.add_subplot(gs5[0, 0])
    grp_styles = {
        "IR_AZ4": ("#2980b9", "o", "AZ-4 Irrigated (IR)"),
        "DR_AZ4": ("#c0392b", "^", "AZ-4 Drought (DR)"),
        "IR_CAL2": ("#16a085", "s", "CAL-2 Irrigated (IR)"),
        "DR_CAL2": ("#d35400", "D", "CAL-2 Drought (DR)"),
    }
    for grp, (col, mrk, lbl) in grp_styles.items():
        sub = scores_ms2[scores_ms2["group"] == grp]
        ax5a.scatter(sub["PC1"], sub["PC2"], c=col, marker=mrk, s=95, edgecolors="black", linewidths=0.8, alpha=0.92, label=lbl)
    ax5a.axhline(0, color="gray", ls=":", lw=0.8)
    ax5a.axvline(0, color="gray", ls=":", lw=0.8)
    ax5a.set_xlabel(f"PC1 ({vr_ms2[0]*100:.1f}% variance — Cultivar Baseline)")
    ax5a.set_ylabel(f"PC2 ({vr_ms2[1]*100:.1f}% variance — Drought Response)")
    ax5a.set_title(f"A. MS2-Clean LC-MS PCA (n={len(ms2_clean_ids)}, Pareto-Scaled)", fontweight="bold")
    ax5a.legend(loc="best", fontsize=8.0, frameon=True)
    ax5a.grid(True, ls="--", alpha=0.25)

    # Panel B: 2x2 OLS Factor Dominance (% of features at BH-FDR < 0.05) + Xenobiotic Audit Note
    ax5b = fig5.add_subplot(gs5[0, 1])
    cats_b = ["Cultivar\n(Additive Main)", "Drought\n(Additive Main)", "Drought × Cultivar\n(Interaction Model)"]
    pct_full = [
        ols_counts["full_add_cultivar_fdr05"] / ols_counts["full_n"] * 100.0,
        ols_counts["full_add_drought_fdr05"] / ols_counts["full_n"] * 100.0,
        ols_counts["full_int_interaction_fdr05"] / ols_counts["full_n"] * 100.0,
    ]
    cnt_full = [
        ols_counts["full_add_cultivar_fdr05"],
        ols_counts["full_add_drought_fdr05"],
        ols_counts["full_int_interaction_fdr05"],
    ]
    pct_ms2 = [
        ols_counts["ms2_add_cultivar_fdr05"] / ols_counts["ms2_clean_n"] * 100.0,
        ols_counts["ms2_add_drought_fdr05"] / ols_counts["ms2_clean_n"] * 100.0,
        ols_counts["ms2_int_interaction_fdr05"] / ols_counts["ms2_clean_n"] * 100.0,
    ]
    cnt_ms2 = [
        ols_counts["ms2_add_cultivar_fdr05"],
        ols_counts["ms2_add_drought_fdr05"],
        ols_counts["ms2_int_interaction_fdr05"],
    ]
    x_b = np.arange(len(cats_b))
    w_b = 0.34
    bars1 = ax5b.bar(x_b - w_b / 2, pct_full, width=w_b, color="#7f8c8d", alpha=0.85, edgecolor="black", label=f"Full Matrix (n={ols_counts['full_n']})")
    bars2 = ax5b.bar(x_b + w_b / 2, pct_ms2, width=w_b, color="#2c3e50", alpha=0.90, edgecolor="black", label=f"MS2-Clean (n={ols_counts['ms2_clean_n']}, {int(xeno_df['ms2_verified'].sum())} xenobiotics removed)")
    for b, cnt, pct in zip(bars1, cnt_full, pct_full):
        ax5b.text(b.get_x() + b.get_width() / 2, pct + 1.0, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, cnt, pct in zip(bars2, cnt_ms2, pct_ms2):
        ax5b.text(b.get_x() + b.get_width() / 2, pct + 1.0, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax5b.set_xticks(x_b)
    ax5b.set_xticklabels(cats_b, fontsize=9.0)
    ax5b.set_ylim(0, max(max(pct_full), max(pct_ms2)) + 11.5)
    ax5b.set_ylabel("% of Features Significant (BH-FDR < 0.05)")
    ax5b.set_title("B. Two-Factor Model: Cultivar Baseline vs. Drought & Interaction", fontweight="bold")
    ax5b.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax5b.text(
        0.98, 0.72,
        f"H0 MS2 Filter: 859 MS2, 1,643 <=5 ppm\nPurged {len(xeno_df)} synthetic xenobiotics\nNaive unadj. p_int<0.05: {ols_counts['full_int_interaction_raw_p05']}/{ols_counts['full_n']}",
        transform=ax5b.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
    )
    ax5b.grid(True, axis="y", ls=":", alpha=0.3)

    # Panel C: Cross-Cultivar Drought Log2FC Concordance (AZ-4 vs CAL-2)
    ax5c = fig5.add_subplot(gs5[1, 0])
    bg = ols_merged_ms2[ols_merged_ms2["add_fdr_drought"] >= 0.05]
    dr_up = core_dr[core_dr["add_beta_drought"] > 0]
    dr_dn = core_dr[core_dr["add_beta_drought"] < 0]
    inter_only = ols_merged_ms2[ols_merged_ms2["fdr_ab"] < 0.05]

    ax5c.scatter(bg["az4_log2fc"], bg["cal2_log2fc"], c="#bdc3c7", s=16, alpha=0.55, label=f"Other Clean Metabolites (n={len(bg)})")
    ax5c.scatter(dr_up["az4_log2fc"], dr_up["cal2_log2fc"], c="#c0392b", s=40, edgecolors="black", linewidths=0.5, alpha=0.90, label=f"Drought Core Up (n={len(dr_up)})")
    ax5c.scatter(dr_dn["az4_log2fc"], dr_dn["cal2_log2fc"], c="#2980b9", s=40, edgecolors="black", linewidths=0.5, alpha=0.90, label=f"Drought Core Down (n={len(dr_dn)})")
    ax5c.scatter(inter_only["az4_log2fc"], inter_only["cal2_log2fc"], c="#f39c12", marker="D", s=48, edgecolors="black", linewidths=0.75, alpha=0.95, zorder=5, label=f"Interaction FDR<0.05 (n={len(inter_only)})")

    lim_c = 4.9
    ax5c.plot([-lim_c, lim_c], [-lim_c, lim_c], color="#2c3e50", ls="--", lw=1.0, alpha=0.6)
    ax5c.axhline(0, color="gray", ls=":", lw=0.8)
    ax5c.axvline(0, color="gray", ls=":", lw=0.8)

    # Annotate key markers with wide non-overlapping offsets into empty quadrants
    label_offsets = {
        "Proline": (-58, 18),
        "6-Methylcoumarin": (24, -14),
        "Caffeic acid": (28, -22),
        "Campestanol": (-52, 26),
        "Pyruvic acid": (-36, -28),
        "Adenine": (24, -22),
        "5'-Methylthioadenosine": (-58, 4),
        "Kaempferol 3-sulfate": (-72, 22),
        "Tyrosine": (18, -14),
    }
    labeled = set()
    for _, row in ols_merged_ms2.sort_values("add_p_drought").iterrows():
        nm = str(row["Compound_name"])
        if nm in label_offsets and nm not in labeled:
            labeled.add(nm)
            dx, dy = label_offsets[nm]
            short_nm = nm.replace("5'-Methylthioadenosine", "5'-MTA").replace("Kaempferol 3-sulfate", "Kaempferol-3S")
            ax5c.annotate(
                short_nm,
                xy=(row["az4_log2fc"], row["cal2_log2fc"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                ha="left" if dx >= 0 else "right",
                arrowprops=dict(arrowstyle="-", color="#34495e", lw=0.75),
            )

    ax5c.set_xlim(-lim_c, lim_c)
    ax5c.set_ylim(-lim_c, lim_c)
    ax5c.set_xlabel("AZ-4 Drought log2 Fold Change (DR / IR)")
    ax5c.set_ylabel("CAL-2 Drought log2 Fold Change (DR / IR)")
    # The title quoted the core's sign agreement
    # without its all-features counterpart. The core is defined as the features
    # already significant for drought in the pooled model, so near-total
    # agreement inside it is partly a selection effect, not an independent
    # finding. Both figures are now shown side by side and the core is labelled
    # as selected, so the reader can see the size of that effect.
    ax5c.set_title(
        f"C. Drought Change Agreement: AZ-4 vs. CAL-2\n"
        f"All MS2-clean (n={len(ols_merged_ms2)}): rho={rho_ms2_all:.3f} ({sign_agree_all:.1f}% same dir.)  |  "
        f"Pooled-FDR set (n={len(core_dr)}): rho={rho_core:.3f} ({sign_agree_core:.1f}%)",
        fontweight="bold",
        fontsize=9.0,
    )
    print(f"[Fig5C] all MS2-clean n={len(ols_merged_ms2)}: rho={rho_ms2_all:.3f}, "
          f"sign agreement {sign_agree_all:.2f}%")
    print(f"[Fig5C] FDR-selected core n={len(core_dr)}: rho={rho_core:.3f}, "
          f"sign agreement {sign_agree_core:.2f}%  (selected on add_fdr_drought < 0.05, "
          f"so this is not independent of the pooled model)")
    ax5c.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax5c.grid(True, ls=":", alpha=0.25)

    # Panel D: Nelson et al. (2019) Field Drought RNA-seq (D1 Overall Asymmetry, D2 Functional Categories)
    gs5d = gs5[1, 1].subgridspec(1, 2, width_ratios=[0.95, 1.45], wspace=0.52)
    ax5d_l = fig5.add_subplot(gs5d[0, 0])
    ax5d_r = fig5.add_subplot(gs5d[0, 1])

    ax5d_l.bar([0, 1], [n_de_down, n_de_up], width=0.52, color=["#2980b9", "#c0392b"], alpha=0.88, edgecolor="black")
    ax5d_l.text(0, n_de_down + 10, f"{n_de_down}\n({n_de_down/n_de_total*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax5d_l.text(1, n_de_up + 10, f"{n_de_up}\n({n_de_up/n_de_total*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax5d_l.set_xticks([0, 1])
    ax5d_l.set_xticklabels(["Lower in\nDrought\n(25% vs. 100%)", "Higher in\nDrought\n(25% vs. 100%)"], fontsize=7.8)
    ax5d_l.set_ylim(0, n_de_down + 75)
    ax5d_l.set_ylabel("Differentially Expressed Genes (padj < 0.05)")
    ax5d_l.set_title(f"D1. Field Drought Genes (n = {n_de_total})\nBinomial p = {binom_de.pvalue:.2e}", fontsize=9.8, fontweight="bold")
    ax5d_l.grid(True, axis="y", ls=":", alpha=0.3)

    sub_cats = b2g_cat_df.iloc[1:].copy()
    y_d = np.arange(len(sub_cats))
    h_d = 0.35
    ax5d_r.barh(y_d - h_d / 2, sub_cats["n_down"], height=h_d, color="#2980b9", alpha=0.88, edgecolor="black", label="Downregulated")
    ax5d_r.barh(y_d + h_d / 2, sub_cats["n_up"], height=h_d, color="#c0392b", alpha=0.88, edgecolor="black", label="Upregulated")
    for idx_r, row_r in enumerate(sub_cats.itertuples()):
        ax5d_r.text(row_r.n_down + 0.6, idx_r - h_d / 2, str(row_r.n_down), va="center", fontsize=8.0, fontweight="bold")
        ax5d_r.text(row_r.n_up + 0.6, idx_r + h_d / 2, str(row_r.n_up), va="center", fontsize=8.0, fontweight="bold")
    ax5d_r.set_yticks(y_d)
    ax5d_r.set_yticklabels(["Osmotic /\nRedox", "Carbohydrate /\nSucrose", "Terpene /\nSterol"], fontsize=8.4)
    ax5d_r.invert_yaxis()
    ax5d_r.set_xlim(0, max(sub_cats["n_down"].max(), sub_cats["n_up"].max()) + 6)
    ax5d_r.set_xlabel("Annotated Transcripts (Nelson et al., 2019)")
    ax5d_r.set_title("D2. Gene Groups Under Field Drought", fontsize=9.8, fontweight="bold")
    ax5d_r.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax5d_r.grid(True, axis="x", ls=":", alpha=0.3)

    fig5.suptitle(
        "Case Study 3: Cultivar Differences, Chemical Screening & Drought Response in Guayule",
        y=0.98,
        fontsize=14,
        fontweight="bold",
    )
    fig5_path = out_dir / "Figure5_Guayule_Drought.png"
    fig5.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig5)

    # 7. Evidence Scorecard (evaluating H1: widespread cultivar-divergent drought rewiring across MS2 features)
    max_inter_p = float(ols_int_full["fdr_ab"].min())
    cultivar_ratio_ms2 = ols_counts["ms2_add_cultivar_fdr05"] / max(ols_counts["ms2_add_drought_fdr05"], 1)
    # -------------------------------------------
    # The four EvidenceItems below previously carried verdict="Refuted" and
    # direction_matches_h1=False as literal strings; adjudicate_evidence was
    # imported but never called, so this case study's verdict was asserted
    # rather than computed. CS1 and CS2A both call it. This block computes the
    # verdicts instead. Each item's choice of statistic is a judgement call and
    # is documented inline so it can be overridden.
    #
    # H1 here is a PREVALENCE claim: "drought drives statistically widespread
    # genotype-specific metabolic interactions (Drought x Cultivar, FDR<0.05)".
    # A prevalence claim is tested by comparing the observed rate with the bar
    # H1 sets, which the CS2B card declares as a reference.
    #
    # This item used the one-sided 95% upper bound
    # on the rate as its p-value and set direction_matches_h1=False by hand.
    # The bound happened to work as a test only because the bar and alpha are
    # both 0.05; with a 10% bar it would have tested the wrong thing, and the
    # hand-typed False meant a rate above the bar would still have refuted H1.
    # It is now an exact two-sided binomial test of the observed rate against
    # the card's bar, with direction read from the card. The bound is kept in
    # the summary as a description.
    n_int = int(ols_counts["full_int_interaction_fdr05"])
    n_feat = int(ols_counts["full_n"])
    rate_obs = n_int / n_feat
    rate_upper = float(beta_dist.ppf(0.95, n_int + 1, n_feat - n_int))
    rate_bar = float(card.prediction_references["Drought_x_Cultivar_Interaction_Rate"])
    p_rate = float(stats.binomtest(n_int, n_feat, p=rate_bar, alternative="two-sided").pvalue)
    # The effect is Cohen's h, the standard effect size for two proportions, so
    # the size gate means "at least small" as it does everywhere else. A raw
    # difference of proportions had needed min_effect=0.0 to avoid demanding a
    # twenty-point gap.
    h_rate = float(2 * np.arcsin(np.sqrt(rate_obs)) - 2 * np.arcsin(np.sqrt(rate_bar)))
    sc_int = score_against_card(
        card, "Drought_x_Cultivar_Interaction_Rate", p_rate, rate_obs,
        effect_size=h_rate, effect_unit="cohens_h",
    )
    ev_interaction = EvidenceItem(
        modality="Metabolomics (2x2 Full Interaction OLS)",
        test_name="Prevalence of Drought x Cultivar interaction across all LC-MS features (H1)",
        statistic_summary=(
            f"{n_int}/{n_feat} features with FDR<0.05 interaction (rate {rate_obs*100:.3f}%); "
            f"exact binomial test against H1's {rate_bar*100:.0f}% bar, two-sided p={p_rate:.3g}; "
            f"one-sided 95% upper bound on the true rate = {rate_upper*100:.3f}%; "
            f"smallest interaction q of any feature = {max_inter_p:.3g}"
        ),
        p_value=p_rate,
        # A prevalence test has no per-feature q. The smallest feature q used
        # to sit in this column; it is in the summary above instead.
        fdr_q_value=None,
        effect_size=sc_int["effect_size"],
        direction_matches_h1=sc_int["direction_matches_h1"],
        verdict=sc_int["verdict"],
        effect_unit="cohens_h",
        warnings=[
            f"Unadjusted interaction p<0.05 flags {ols_counts['full_int_interaction_raw_p05']}/{n_feat} "
            "features, none surviving BH-FDR.",
        ] + sc_int["warnings"],
    )

    # Item 2: cultivar dominance is H2's prediction, not evidence against H1.
    # Refuting H1 does not support H2 and evidence for H2 does not refute H1,
    # so this is recorded as H2 evidence and excluded from the H1 scorecard.
    ev_h2_cultivar = EvidenceItem(
        modality="Metabolomics (MS2-Clean 2x2 OLS) [scores H2, not H1]",
        test_name="Constitutive cultivar architecture vs drought response (H2 prediction)",
        statistic_summary=(
            f"Cultivar FDR<0.05={ols_counts['ms2_add_cultivar_fdr05']}/{ols_counts['ms2_clean_n']} "
            f"({cultivar_ratio_ms2:.1f}x Drought={ols_counts['ms2_add_drought_fdr05']}); "
            f"localized interactions={ols_counts['ms2_int_interaction_fdr05']}/{ols_counts['ms2_clean_n']}"
        ),
        p_value=None,
        fdr_q_value=None,
        effect_size=None,
        direction_matches_h1=None,
        verdict="Inconclusive",
        warnings=[
            "Scores H2's own prediction; not counted toward the H1 verdict.",
            f"H0 xenobiotic filter flagged {len(xeno_df)} synthetic compounds "
            f"({int(xeno_df['ms2_verified'].sum())} carrying MS2 scores).",
        ],
    )

    # Item 3: H1 predicts genotype-SPECIFIC (divergent) drought responses.
    # Observed concordance across all MS2-clean features points the other way.
    # Uses rho over all MS2-clean features, not the drought-FDR core: selecting
    # features significant in the pooled model and then reporting that they
    # agree across cultivars is circular.
    # Direction was a hand-typed False, so a
    # strongly NEGATIVE rho (the cultivars responding in opposite directions,
    # which is H1's own prediction) would also have refuted H1. Direction now
    # comes from the CS2B card. The test is against the card's reference: the
    # usual Spearman test when it is 0, a Fisher z test against the bar
    # otherwise, so the p-value always tests the same thing direction is read
    # from.
    conc_ref = float(card.prediction_references.get("Cross_Cultivar_Drought_Concordance", 0.0))
    n_conc = int(len(ols_merged_ms2))
    if conc_ref == 0.0:
        p_conc = float(p_ms2_all)
    else:
        # Fieller, Hartley and Pearson (1957) variance for Spearman's rho.
        z_conc = (np.arctanh(rho_ms2_all) - np.arctanh(conc_ref)) / np.sqrt(1.06 / (n_conc - 3))
        p_conc = float(2.0 * stats.norm.sf(abs(z_conc)))
    # Effect is Cohen's q, the Fisher-z distance from the reference: the
    # conventional effect size for a correlation against a value.
    q_conc = float(np.arctanh(rho_ms2_all) - np.arctanh(conc_ref))
    sc_conc = score_against_card(card, "Cross_Cultivar_Drought_Concordance", p_conc,
                                 float(rho_ms2_all), effect_size=q_conc, effect_unit="cohens_q")
    ev_concordance = EvidenceItem(
        modality="Metabolomics (Cross-Cultivar Drought Concordance)",
        test_name="AZ-4 vs CAL-2 drought log2FC concordance across all MS2-clean features",
        statistic_summary=(
            f"All MS2-clean Spearman rho={rho_ms2_all:.3f} (p={p_ms2_all:.2e}, "
            f"{sign_agree_all:.1f}% sign agreement). Selected drought-FDR core (n={len(core_dr)}): "
            f"rho={rho_core:.3f}, {sign_agree_core:.1f}% - reported for completeness only, as "
            "selection on the pooled model makes it non-independent."
        ),
        p_value=p_conc,
        fdr_q_value=None,
        effect_size=sc_conc["effect_size"],
        direction_matches_h1=sc_conc["direction_matches_h1"],
        verdict=sc_conc["verdict"],
        warnings=sc_conc["warnings"],
        effect_unit="cohens_q",
    )

    # Item 4: Nelson et al. is a different dataset with a single genotype, so it
    # tests the direction of the drought response rather than genotype
    # specificity. Recorded as context; it cannot speak to H1 either way.
    ev_nelson = EvidenceItem(
        modality="Transcriptomics (Nelson et al. 2019 Field Drought) [context]",
        test_name="Field deficit irrigation directional transcriptional program (I25 vs I100)",
        statistic_summary=(
            f"{n_de_down} downregulated vs {n_de_up} upregulated DEGs (n={n_de_total}, "
            f"two-sided binom p={binom_de.pvalue:.2e}); Terpene/Sterol "
            f"{b2g_cat_df.loc[3, 'n_down']} down vs {b2g_cat_df.loc[3, 'n_up']} up"
        ),
        p_value=float(binom_de.pvalue),
        fdr_q_value=float(binom_de.pvalue),
        effect_size=float((n_de_down - n_de_up) / n_de_total),
        direction_matches_h1=None,
        verdict="Inconclusive",
        warnings=[
            "Single genotype, field trial: tests direction of drought response, "
            "not the genotype specificity H1 predicts. Context only.",
        ],
    )

    ev_items = [ev_interaction, ev_h2_cultivar, ev_concordance, ev_nelson]
    # ------------------------------------------------------------------------

    scorecard = summarize_scorecard(card, ev_items)

    # Round 2 Hypothesis Card (exploratory): promote H2 (constitutive cultivar dominance
    # + conserved drought core + Nelson et al. field RNA-seq downregulation) to primary
    # claim using MOTH's existing scoring engine, with no core-app special cases. All
    # three numbers it scores were already computed and reported in Round 1 above, so
    # this scorecard describes the data rather than testing H2 on unseen data.
    card_r2 = HypothesisCard(
        id="CS3_H2_CONSERVED_DROUGHT",
        title="Guayule Round 2 (H2 Promoted, Exploratory): Cultivar Baseline Dominance & Conserved Drought Core",
        domain="Plant Biology",
        h1_statement=(
            "Baseline genetic differences between AZ-4 and CAL-2 affect more MS2-clean metabolites "
            "than drought, drought shifts correlate positively across cultivars, and independent "
            "field deficit-irrigation RNA-seq (Nelson et al., 2019) shows net downregulation."
        ),
        h0_or_h2_statement=(
            "Drought matches or exceeds cultivar baseline differences, drought shifts show no "
            "positive cross-cultivar correlation, or field drought DEGs show no net downregulation."
        ),
        null_models=["H0 (MS2 Xenobiotic Contamination): Synthetic pharmaceuticals distort metabolome patterns."],
        target_compartments=["Bark parenchyma LC-MS", "Field drought RNA-seq"],
        condition_groups=["AZ-4 vs CAL-2", "Irrigated vs Dryland", "Field I25 vs I100"],
        marker_genes={},
        predicted_directions={
            "Constitutive_Cultivar_Exceeds_Drought": "up",
            "Cross_Cultivar_Drought_Concordance": "up",
            "Field_Drought_Net_Downregulation_Nelson2019": "down",
        },
        prediction_references={
            "Constitutive_Cultivar_Exceeds_Drought": 0.5,
            "Cross_Cultivar_Drought_Concordance": 0.0,
            "Field_Drought_Net_Downregulation_Nelson2019": 0.5,
        },
        notes=(
            "Exploratory, not validation. Same LC-MS matrix as Round 1 for the first two items "
            "(awaiting a second cultivar trial for independent replication); Nelson et al. (2019) "
            "field RNA-seq is independent of the LC-MS data but was already scored in Round 1. "
            "All three numbers were seen before this card was written."
        ),
    )
    n_cult_ms2 = int(ols_counts["ms2_add_cultivar_fdr05"])
    n_dr_ms2 = int(ols_counts["ms2_add_drought_fdr05"])
    n_both_sum = n_cult_ms2 + n_dr_ms2
    p_cult_share = float(stats.binomtest(n_cult_ms2, n_both_sum, 0.5).pvalue) if n_both_sum > 0 else 1.0
    cult_share = float(n_cult_ms2 / n_both_sum) if n_both_sum > 0 else 0.5
    h_cult_share = float(2 * np.arcsin(np.sqrt(cult_share)) - 2 * np.arcsin(np.sqrt(0.5)))
    sc_r2_cult = score_against_card(
        card_r2, "Constitutive_Cultivar_Exceeds_Drought", p_cult_share, cult_share,
        effect_size=h_cult_share, effect_unit="cohens_h",
    )
    q_r2_conc = float(np.arctanh(rho_ms2_all))
    sc_r2_conc = score_against_card(
        card_r2, "Cross_Cultivar_Drought_Concordance", float(p_ms2_all), float(rho_ms2_all),
        effect_size=q_r2_conc, effect_unit="cohens_q",
    )
    frac_up_nelson = float(n_de_up / n_de_total)
    h_nelson = float(2 * np.arcsin(np.sqrt(frac_up_nelson)) - 2 * np.arcsin(np.sqrt(0.5)))
    sc_r2_nelson = score_against_card(
        card_r2, "Field_Drought_Net_Downregulation_Nelson2019", float(binom_de.pvalue), frac_up_nelson,
        effect_size=h_nelson, effect_unit="cohens_h",
    )
    ev_items_r2 = [
        EvidenceItem(
            modality="Metabolomics (MS2-Clean 2x2 OLS — same matrix as Round 1)",
            test_name="Cultivar share of main-effect FDR<0.05 hits (vs 50% parity)",
            statistic_summary=f"{n_cult_ms2} cultivar vs {n_dr_ms2} drought ({cult_share*100:.1f}% cultivar share, binom p={p_cult_share:.2e})",
            p_value=p_cult_share,
            fdr_q_value=None,
            effect_size=h_cult_share,
            effect_unit="cohens_h",
            direction_matches_h1=sc_r2_cult["direction_matches_h1"],
            verdict=sc_r2_cult["verdict"],
            warnings=["Same LC-MS matrix as Round 1; independent cultivar trial needed for full replication.",
                      "Exploratory: this card was written after the Round 1 results were seen, so this item describes the data rather than testing a prediction made before it.",
                      "Binomial test treats each feature as independent; correlated features make this p value smaller than it should be."] + sc_r2_cult["warnings"],
        ),
        EvidenceItem(
            modality="Metabolomics (Cross-Cultivar Drought Concordance — same matrix as Round 1)",
            test_name="AZ-4 vs CAL-2 drought log2FC Spearman rho (all MS2-clean features)",
            statistic_summary=f"rho={rho_ms2_all:.3f}, p={p_ms2_all:.2e}, {sign_agree_all:.1f}% same-direction agreement",
            p_value=float(p_ms2_all),
            fdr_q_value=None,
            effect_size=q_r2_conc,
            effect_unit="cohens_q",
            direction_matches_h1=sc_r2_conc["direction_matches_h1"],
            verdict=sc_r2_conc["verdict"],
            warnings=["Same LC-MS matrix as Round 1; independent cultivar trial needed for full replication.",
                      "Same statistic as the Round 1 concordance item, scored against the opposite "
                      "predicted direction: refuting H1 there and supporting H2 here are one result, "
                      "not two."] + sc_r2_conc["warnings"],
        ),
        EvidenceItem(
            modality="Transcriptomics (Nelson et al. 2019 — independent field RNA-seq)",
            test_name="Field deficit irrigation fraction upregulated (vs 50% parity)",
            statistic_summary=f"{n_de_up} up vs {n_de_down} down ({frac_up_nelson*100:.1f}% up, binom p={binom_de.pvalue:.2e})",
            p_value=float(binom_de.pvalue),
            fdr_q_value=None,
            effect_size=h_nelson,
            effect_unit="cohens_h",
            direction_matches_h1=sc_r2_nelson["direction_matches_h1"],
            verdict=sc_r2_nelson["verdict"],
            warnings=["Same Nelson et al. (2019) counts already scored in Round 1: independent of the "
                      "LC-MS data, but not unseen when this card was written.",
                      "Binomial test treats each feature as independent; correlated features make this p value smaller than it should be."] + sc_r2_nelson["warnings"],
        ),
    ]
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
            "module3_tabular_omics": {
                "source_type": "phan_guayule_lcms_2x2",
                "doi": "10.1007/s11306-026-02487-5",
                "n_features_total": ols_counts["full_n"],
                "n_ms2_verified": int(len(ms2_all_ids)),
                "n_ms2_clean": ols_counts["ms2_clean_n"],
                "n_xenobiotics_flagged": int(len(xeno_df)),
            },
            "module1_transcriptomics": {
                "source_type": "nelson_2019_field_drought_de",
                "doi": "10.1186/s12870-019-2106-2",
                "n_de_genes": n_de_total,
            },
        },
        scorecard=scorecard,
    )
    build_reproducibility_bundle(
        out_dir / "cs2b_reproducibility_bundle.zip",
        manifest,
        figures={"Figure5_Guayule_Drought": fig5_path.read_bytes()},
        tables={
            "cs2b_ms2_twofactor_ols": ols_merged_ms2,
            "cs2b_ms2_interactions_fdr05": inter_hits,
            "cs2b_xenobiotics_filtered": xeno_df,
            "cs2b_metabolite_class_summary": class_df,
            "cs2b_nelson2019_b2g_categories": b2g_cat_df,
        },
    )

    summary = {
        "audit": {
            "total_features": int(len(df_raw)),
            "ms2_verified": int(aud["ms2_verified"].sum()),
            "ms2_clean": int(len(ms2_clean_ids)),
            "ppm_pass_5": int(aud["ppm_pass"].sum()),
            "xenobiotics_flagged": int(aud["xenobiotic_flag"].sum()),
            "xenobiotics_passing_ms2": int((aud["ms2_verified"] & aud["xenobiotic_flag"]).sum()),
            "xenobiotic_names": xeno_df["Compound_name"].tolist(),
        },
        "pca_variance_ratio": {
            "full": [float(vr_full[0]), float(vr_full[1])],
            "ms2_clean": [float(vr_ms2[0]), float(vr_ms2[1])],
        },
        "ols_counts": ols_counts,
        "naive_subgroup_welch_fdr05": {
            "az4_only": int((de_az4["fdr_q_value"] < 0.05).sum()),
            "cal2_only": int((de_cal2["fdr_q_value"] < 0.05).sum()),
            "pooled_ms2_welch": int((de_pooled_dr["fdr_q_value"] < 0.05).sum()),
        },
        "cross_cultivar_concordance": {
            "all_ms2_spearman_rho": float(rho_ms2_all),
            "all_ms2_spearman_p": float(p_ms2_all),
            "all_ms2_pearson_r": float(r_ms2_all),
            "all_ms2_sign_agree_pct": sign_agree_all,
            "core_drought_n": int(len(core_dr)),
            "core_drought_spearman_rho": float(rho_core),
            "core_drought_spearman_p": float(p_core),
            "core_drought_pearson_r": float(r_core),
            "core_drought_sign_agree_pct": sign_agree_core,
        },
        "top_drought_markers": top_drought_markers,
        "localized_interactions_fdr05": inter_hits[
            ["feat_id", "Compound_ID", "Compound_name", "add_beta_drought", "add_beta_cultivar", "beta_ab", "p_ab", "fdr_ab", "az4_log2fc", "cal2_log2fc"]
        ].to_dict(orient="records"),
        "metabolite_classes": class_df.to_dict(orient="records"),
        "nelson2019_field_rna": {
            "n_total_de": n_de_total,
            "n_down_i25_lt_i100": n_de_down,
            "n_up_i25_gt_i100": n_de_up,
            "binom_p_two_sided": float(binom_de.pvalue),
            "b2g_categories": b2g_cat_df.to_dict(orient="records"),
        },
        "overall_verdict": scorecard.overall_verdict,
        "pivot_recommendation": scorecard.pivot_recommendation,
        "round2_h2_scorecard": r2_summary,
    }
    (out_dir / "cs2b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
