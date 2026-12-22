"""Case Study 2A Runner: Dandelion-Type Articulated Laticifers in Lactuca sativa (GSE241604, N=53 + PLAZA Dicots 5.0)."""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA

from moth_omics import configure_ssl
from moth_omics.paths import get_data_dir, get_repo_root
from moth_omics.core.codegen import build_reproducibility_bundle, generate_manifest_json
from moth_omics.core.hypothesis import (
    EvidenceItem,
    get_preset_cards,
    score_against_card,
    summarize_scorecard,
)
from moth_omics.core.transcriptomics import (
    plot_multiomic_dotplot,
    run_two_factor_ols,
    score_pathway_zscores,
    test_pathway_permutation_null,
)

COLD_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE241nnn/GSE241604/suppl/GSE241604_Ls_PI284.UC_Cold_cpm_value.csv.gz"
ABIOTIC_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE241nnn/GSE241604/suppl/GSE241604_Ls_abiotic_cpm_value.csv.gz"
PLAZA_DESC_URL = "https://ftp.psb.ugent.be/pub/plaza/plaza_public_dicots_05/Descriptions/gene_description.lsa.csv.gz"

PATHWAY_RULES: Dict[str, Tuple[List[str], str]] = {
    "Rubber_CPT_SRPP": (
        ["2.5.1.20", "2.5.1.87", "k11778", "pf05755", "rubber", "cis-prenyl", "dehydrodolichyl", "undecaprenyl pyrophosphate"],
        "Primary rubber transferase & REF/SRPP particle coat",
    ),
    "MVA_Isoprenoid": (
        ["k01641", "k00021", "k00869", "k00938", "k01597", "k01823", "k00787", "4.1.1.33", "hydroxymethylglutaryl", "mevalonate", "farnesyl pyrophosphate synthase"],
        "Cytosolic MVA & FPP precursor supply",
    ),
    "MEP_Plastid": (
        ["k01662", "k00099", "1.1.1.267", "2.2.1.7", "deoxy-d-xylulose", "methylerythritol"],
        "Plastidial MEP isoprenoid branch",
    ),
    "Sesquiterpene_Lactone": (
        ["4.2.3.23", "1.1.1.314", "1.14.13.120", "k15803", "germacrene", "costunolide"],
        "Competing laticifer FPP sink (GAS/GAO/COS)",
    ),
    "Sterol_Triterpene": (
        ["2.5.1.21", "5.4.99.39", "2.1.1.142", "1.14.13.173", "1.14.13.134", "squalene synthase", "squalene monooxygenase", "beta-amyrin", "cycloartenol"],
        "Competing squalene/sterol/triterpene branch",
    ),
    "Inulin_Fructan": (
        ["2.4.1.99", "2.4.1.100", "3.2.1.153", "fructosyltransferase", "inulinase"],
        "Competing sucrose-to-inulin reserve sink",
    ),
    "Flavonoid_Phenylprop": (
        ["k10775", "k00660", "2.3.1.74", "1.14.11.23", "phenylalanine ammonia-lyase", "chalcone synthase", "flavonol synthase"],
        "Stress phenylpropanoid / flavonoid sink",
    ),
    "Cold_Ctrl_CBF_COR": (
        ["dehydration-responsive element-binding", "cold-regulated", "c-repeat"],
        "Canonical cold acclimation positive control",
    ),
    "Heat_Ctrl_HSP": (
        ["heat shock protein 70", "heat shock 70", "heat stress transcription"],
        "Canonical heat shock positive control",
    ),
    "Drought_ABA_Ctrl": (
        ["9-cis-epoxycarotenoid dioxygenase", "abscisic acid", "late embryogenesis abundant", "dehydrin"],
        "Canonical osmotic / ABA positive control",
    ),
}


def _ensure_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    configure_ssl()
    resp = requests.get(url, headers={"User-Agent": "moth-omics/1.0"}, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _parse_cold_meta(cols: List[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        m = re.match(r"^(PI284|UC)_(0h|4h|24h|7d)(\d+)$", c)
        geno, tp, rep = (m.group(1), m.group(2), m.group(3)) if m else ("UNK", "UNK", "1")
        rows.append({"sample_id": c, "cohort": "Cold", "genotype": geno, "stress": "Cold", "timepoint": tp, "replicate": rep, "group": f"{geno}_{tp}"})
    return pd.DataFrame(rows).set_index("sample_id", drop=False)


def _parse_abiotic_meta(cols: List[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        parts = c.split(".")
        stress, tp, rep = (parts[0], parts[1], parts[2]) if len(parts) == 3 else ("UNK", "UNK", "1")
        rows.append({"sample_id": c, "cohort": "Abiotic", "genotype": "Salinas_wt", "stress": stress, "timepoint": tp, "replicate": rep, "group": f"{stress}_{tp}"})
    return pd.DataFrame(rows).set_index("sample_id", drop=False)


def main() -> None:
    root = get_repo_root()
    data_dir = get_data_dir(create=True) / "cs2a_lactuca"
    out_dir = root / "results" / "cs2a_lactuca"
    out_dir.mkdir(parents=True, exist_ok=True)

    card = get_preset_cards()["CS2A_LACTUCA_LATICIFERS"]

    cold_gz = _ensure_file(COLD_URL, data_dir / "GSE241604_Ls_PI284.UC_Cold_cpm_value.csv.gz")
    abio_gz = _ensure_file(ABIOTIC_URL, data_dir / "GSE241604_Ls_abiotic_cpm_value.csv.gz")
    plaza_gz = _ensure_file(PLAZA_DESC_URL, data_dir / "gene_description.lsa.csv.gz")

    df_cold = pd.read_csv(cold_gz, index_col=0)
    df_abio = pd.read_csv(abio_gz, index_col=0)
    meta_cold = _parse_cold_meta(list(df_cold.columns))
    meta_abio = _parse_abiotic_meta(list(df_abio.columns))

    log_cold = np.log2(df_cold.astype(np.float64) + 1.0)
    log_abio = np.log2(df_abio.astype(np.float64) + 1.0)

    # Load official PLAZA Dicots 5.0 annotations
    plaza_raw = gzip.decompress(plaza_gz.read_bytes()).decode("utf-8", errors="replace")
    plaza_rows = [ln.split("\t") for ln in plaza_raw.splitlines() if ln and not ln.startswith("#")]
    plaza_df = pd.DataFrame(plaza_rows, columns=["locus", "field", "description"])
    desc_map = plaza_df.groupby("locus")["description"].apply(lambda s: " | ".join(s.astype(str).unique())).to_dict()

    # Replicate Pearson QC across all 18 groups
    qc_rows: List[Dict[str, Any]] = []
    for log_m, meta_m in ((log_cold, meta_cold), (log_abio, meta_abio)):
        for grp, sub in meta_m.groupby("group"):
            cols = sub["sample_id"].tolist()
            if len(cols) < 2:
                continue
            corr = log_m[cols].corr()
            vals = [float(corr.iloc[i, j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
            qc_rows.append({
                "cohort": sub["cohort"].iloc[0],
                "group": grp,
                "n_reps": len(cols),
                "min_pearson_r": float(min(vals)),
                "mean_pearson_r": float(np.mean(vals)),
            })
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(out_dir / "cs2a_qc.csv", index=False)

    # Unbiased KEGG/EC/PFAM gene set discovery on expressed genes (mean CPM >= 1.0)
    def _build_sets(cpm_df: pd.DataFrame) -> Tuple[Dict[str, List[str]], pd.DataFrame]:
        expressed = cpm_df.index[cpm_df.mean(axis=1) >= 1.0]
        base_ids = expressed.str.replace(r"\.\d+$", "", regex=True)
        gene_sets: Dict[str, List[str]] = {}
        ann_rows: List[Dict[str, Any]] = []
        for pw, (kws, role) in PATHWAY_RULES.items():
            matched: List[str] = []
            for tx_id, base_id in zip(expressed, base_ids):
                d = desc_map.get(str(base_id), "")
                if d and any(k in d.lower() for k in kws):
                    matched.append(str(tx_id))
                    ann_rows.append({"pathway": pw, "role": role, "transcript_id": str(tx_id), "locus_id": str(base_id), "plaza_description": d[:140]})
            gene_sets[pw] = matched
        return gene_sets, pd.DataFrame(ann_rows)

    sets_cold, ann_cold = _build_sets(df_cold)
    sets_abio, ann_abio = _build_sets(df_abio)
    pd.concat([ann_cold.assign(cohort="Cold"), ann_abio.assign(cohort="Abiotic")], ignore_index=True).to_csv(
        out_dir / "cs2a_pathway_genes.csv", index=False
    )

    # Competitive 1,000-iteration random-gene-set permutation tests across all 4 stress endpoints!
    cold_0h = meta_cold[meta_cold["timepoint"] == "0h"]["sample_id"].tolist()
    cold_7d = meta_cold[meta_cold["timepoint"] == "7d"]["sample_id"].tolist()
    abio_0h = meta_abio[meta_abio["group"] == "Control_0h"]["sample_id"].tolist()
    dr_48 = meta_abio[meta_abio["group"] == "Drought_48h"]["sample_id"].tolist()
    ht_48 = meta_abio[meta_abio["group"] == "Heat_48h"]["sample_id"].tolist()
    sa_48 = meta_abio[meta_abio["group"] == "Salt_48h"]["sample_id"].tolist()

    perm_frames: List[pd.DataFrame] = []
    for label, lm, gsets, ga, gb in (
        ("Cold_7d_vs_0h", log_cold, sets_cold, cold_7d, cold_0h),
        ("Drought_48h_vs_0h", log_abio, sets_abio, dr_48, abio_0h),
        ("Heat_48h_vs_0h", log_abio, sets_abio, ht_48, abio_0h),
        ("Salt_48h_vs_0h", log_abio, sets_abio, sa_48, abio_0h),
    ):
        res_p = test_pathway_permutation_null(lm, gsets, ga, gb, n_perm=1000, seed=42)
        res_p["contrast"] = label
        perm_frames.append(res_p)

    perm_df = pd.concat(perm_frames, ignore_index=True)
    perm_df.to_csv(out_dir / "cs2a_pathway_permutation_stats.csv", index=False)

    # 2x2 Genotype x Cold OLS (PI284 vs UC x 7d vs 0h) across expressed genes
    cold_0_7 = meta_cold[meta_cold["timepoint"].isin(["0h", "7d"])].copy()
    exp_cold_genes = df_cold.index[df_cold[cold_0_7.index].mean(axis=1) >= 1.0].tolist()
    ols_cold = run_two_factor_ols(
        log_cold,
        cold_0_7,
        factor_a_col="genotype",
        factor_a_pos="PI284",
        factor_b_col="timepoint",
        factor_b_pos="7d",
        genes=exp_cold_genes,
        include_interaction=True,
    )
    ols_cold.to_csv(out_dir / "cs2a_cold_genotype_interaction.csv", index=False)

    # Also test 2x2 OLS directly on Cold cohort pathway Z-scores!
    z_cold_full = score_pathway_zscores(log_cold, sets_cold, sample_cols=list(df_cold.columns))
    z_abio_full = score_pathway_zscores(log_abio, sets_abio, sample_cols=list(df_abio.columns))
    ols_cold_pw = run_two_factor_ols(
        z_cold_full,
        cold_0_7,
        factor_a_col="genotype",
        factor_a_pos="PI284",
        factor_b_col="timepoint",
        factor_b_pos="7d",
        genes=list(z_cold_full.index),
        include_interaction=True,
    )
    ols_cold_pw.to_csv(out_dir / "cs2a_cold_pathway_interaction.csv", index=False)

    # Longitudinal trajectory tables
    traj_rows: List[Dict[str, Any]] = []
    for cohort_name, zm, mm in (("Cold", z_cold_full, meta_cold), ("Abiotic", z_abio_full, meta_abio)):
        for pw in zm.index:
            for (st_name, tp), sub in mm.groupby(["stress", "timepoint"]):
                vals = zm.loc[pw, sub["sample_id"]].values.astype(float)
                traj_rows.append({
                    "cohort": cohort_name,
                    "pathway": pw,
                    "stress": st_name,
                    "timepoint": tp,
                    "n": len(vals),
                    "mean_z": float(np.mean(vals)),
                    "sem_z": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                })
    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv(out_dir / "cs2a_longitudinal_trajectories.csv", index=False)

    # PCA on Abiotic Stress Matrix (top 5,000 most variable expressed genes)
    exp_abio_df = log_abio.loc[df_abio.mean(axis=1) >= 1.0]
    top_var_idx = exp_abio_df.var(axis=1).sort_values(ascending=False).head(5000).index
    pca_ab = PCA(n_components=2)
    sc_ab = pca_ab.fit_transform(exp_abio_df.loc[top_var_idx].T.values)
    vr_ab = pca_ab.explained_variance_ratio_
    df_pca_ab = pd.DataFrame(sc_ab, index=df_abio.columns, columns=["PC1", "PC2"]).join(meta_abio)

    # Compute competitive 1,000-iter null arrays for Salt FPP fork & Cold Inulin surge for plotting Panel D
    def _get_null_dist(log_expr: pd.DataFrame, pw_genes: List[str], ga: List[str], gb: List[str], n_perm: int = 1000, seed: int = 42):
        sub = log_expr[ga + gb].astype(np.float64)
        sd = sub.std(axis=1, ddof=1)
        sub = sub.loc[np.isfinite(sd) & (sd > 0.0)]
        z_all = sub.sub(sub.mean(axis=1), axis=0).div(sd.loc[sub.index], axis=0)
        gdz = z_all[ga].mean(axis=1).values - z_all[gb].mean(axis=1).values
        idx_map = {str(g): i for i, g in enumerate(z_all.index)}
        pidx = [idx_map[g] for g in pw_genes if g in idx_map]
        obs = float(gdz[pidx].mean())
        rng = np.random.default_rng(seed)
        null = np.array([gdz[rng.choice(len(gdz), size=len(pidx), replace=False)].mean() for _ in range(n_perm)])
        return obs, null

    def _row(contrast: str, pw: str) -> pd.Series:
        return perm_df[(perm_df["contrast"] == contrast) & (perm_df["pathway"] == pw)].iloc[0]

    r_salt_rub = _row("Salt_48h_vs_0h", "Rubber_CPT_SRPP")
    r_salt_mva = _row("Salt_48h_vs_0h", "MVA_Isoprenoid")
    r_heat_rub = _row("Heat_48h_vs_0h", "Rubber_CPT_SRPP")
    r_dr_rub = _row("Drought_48h_vs_0h", "Rubber_CPT_SRPP")
    r_cold_rub = _row("Cold_7d_vs_0h", "Rubber_CPT_SRPP")
    r_salt_stl = _row("Salt_48h_vs_0h", "Sesquiterpene_Lactone")
    r_cold_inu = _row("Cold_7d_vs_0h", "Inulin_Fructan")

    obs_salt_rub, null_salt_rub = _get_null_dist(log_abio, sets_abio["Rubber_CPT_SRPP"], sa_48, abio_0h, n_perm=1000, seed=42)
    obs_dr_rub, null_dr_rub = _get_null_dist(log_abio, sets_abio["Rubber_CPT_SRPP"], dr_48, abio_0h, n_perm=1000, seed=45)
    obs_salt_mva, null_salt_mva = _get_null_dist(log_abio, sets_abio["MVA_Isoprenoid"], sa_48, abio_0h, n_perm=1000, seed=43)
    obs_cold_inu, null_cold_inu = _get_null_dist(log_cold, sets_cold["Inulin_Fructan"], cold_7d, cold_0h, n_perm=1000, seed=44)

    # ==================================================================
    # 4. GENERATE UNIFIED 300-DPI FIGURE 4 (Lactuca 4-Stress FPP & Sucrose Fork)
    # ==================================================================
    fig4 = plt.figure(figsize=(17.5, 13.0), dpi=300, facecolor="white")
    gs4 = fig4.add_gridspec(2, 2, wspace=0.30, hspace=0.38)

    # Panel A: Abiotic Stress PCA (Drought, Heat, Salt, Control)
    ax4a = fig4.add_subplot(gs4[0, 0])
    st_pal = {"Control": "#2c3e50", "Drought": "#d35400", "Heat": "#c0392b", "Salt": "#2980b9"}
    markers = {"0h": "o", "5h": "^", "24h": "s", "48h": "D"}
    for (st_n, tp), sub in df_pca_ab.groupby(["stress", "timepoint"]):
        ax4a.scatter(
            sub["PC1"], sub["PC2"],
            c=st_pal.get(st_n, "#7f8c8d"),
            marker=markers.get(tp, "o"),
            s=70, edgecolors="black", linewidths=0.6, alpha=0.9,
            label=f"{st_n} {tp}",
        )
    ax4a.axhline(0, color="gray", ls=":", lw=0.8)
    ax4a.axvline(0, color="gray", ls=":", lw=0.8)
    ax4a.set_xlabel(f"PC1 ({vr_ab[0]*100:.1f}% variance)")
    ax4a.set_ylabel(f"PC2 ({vr_ab[1]*100:.1f}% variance)")
    ax4a.set_title("A. Overall Gene Expression PCA Across Stresses (GSE241604, n=30)", fontweight="bold")
    ax4a.legend(loc="upper right", ncol=2, fontsize=7.2, frameon=True)
    ax4a.grid(True, ls="--", alpha=0.25)

    # Panel B: Derek's Signature Multi-Omic DotPlot (Pathway Delta-Z, size = -log10(FDR q))
    ax4b = fig4.add_subplot(gs4[0, 1])
    pw_order = [
        "Rubber_CPT_SRPP", "MVA_Isoprenoid", "MEP_Plastid",
        "Sesquiterpene_Lactone", "Sterol_Triterpene", "Inulin_Fructan", "Flavonoid_Phenylprop",
        "Cold_Ctrl_CBF_COR", "Heat_Ctrl_HSP", "Drought_ABA_Ctrl",
    ]
    c_order = ["Cold_7d_vs_0h", "Drought_48h_vs_0h", "Heat_48h_vs_0h", "Salt_48h_vs_0h"]
    c_labels = ["Cold\n(7d vs 0h)", "Drought\n(48h vs 0h)", "Heat\n(48h vs 0h)", "Salt\n(48h vs 0h)"]
    piv_dz = perm_df.pivot(index="pathway", columns="contrast", values="delta_z").reindex(index=pw_order, columns=c_order)
    piv_pp = perm_df.pivot(index="pathway", columns="contrast", values="perm_p_value").reindex(index=pw_order, columns=c_order)
    piv_q = perm_df.pivot(index="pathway", columns="contrast", values="perm_fdr_q").reindex(index=pw_order, columns=c_order)

    star_df = pd.DataFrame(index=pw_order, columns=c_order, dtype=object)
    n_starred = 0
    for r in piv_dz.index:
        for c in piv_dz.columns:
            q_v = piv_q.loc[r, c]
            star = "" if pd.isna(q_v) else ("**" if q_v < 0.01 else ("*" if q_v < 0.05 else ""))
            n_starred += bool(star)
            star_df.loc[r, c] = star

    size_df_4b = pd.DataFrame(
        np.clip(-np.log10(np.maximum(piv_q.fillna(1.0).to_numpy(dtype=np.float64), 1e-6)), 0.0, 2.0),
        index=pw_order,
        columns=c_order,
    )
    print(f"[Fig4B] {n_starred} of {piv_dz.size} cells survive FDR; "
          f"lowest q = {float(piv_q.min().min()):.3f}, "
          f"lowest raw perm p = {float(piv_pp.min().min()):.4f}")
    plot_multiomic_dotplot(
        color_df=piv_dz,
        size_df=size_df_4b,
        sig_mask_df=star_df,
        cmap="RdYlBu_r",
        vmin=-2.3,
        vmax=2.3,
        center=0.0,
        color_label="Pathway ΔZ (Stress - 0h)",
        size_label="-log10(FDR q)",
        title=(
            "B. Pathway Changes by Stress\n(40 Tests; None Pass FDR < 0.05)"
            if n_starred == 0 else
            "B. Pathway Changes by Stress (* FDR < 0.05, ** FDR < 0.01)"
        ),
        style_preset="compact",
        dot_edge_lw=1.4,
        smallest_dot=65.0,
        largest_dot=520.0,
        size_vmax=2.0,
        ax=ax4b,
    )
    ax4b.set_xticklabels(c_labels, fontsize=8.5, rotation=0, ha="center")
    ax4b.set_yticklabels([p.replace("_", " ") for p in pw_order], fontsize=8.2)
    ax4b.set_xlabel("")
    ax4b.set_ylabel("")

    # Panel C: Longitudinal Metabolic Fork Under Salt (0h -> 48h) & Cold (0h -> 7d)
    gs4c = gs4[1, 0].subgridspec(1, 2, wspace=0.30)
    ax4c_l = fig4.add_subplot(gs4c[0, 0])
    ax4c_r = fig4.add_subplot(gs4c[0, 1])

    tp_salt = ["0h", "5h", "24h", "48h"]
    for pw, col, lbl in (
        ("Rubber_CPT_SRPP", "#2980b9", "Rubber CPT/SRPP"),
        ("MVA_Isoprenoid", "#8e44ad", "MVA Precursors"),
        ("Sesquiterpene_Lactone", "#c0392b", "Sesquiterp. Lactones"),
        ("Flavonoid_Phenylprop", "#d35400", "Flavonoids"),
    ):
        ys, es = [], []
        for tp in tp_salt:
            st_match = "Control" if tp == "0h" else "Salt"
            r = traj_df[(traj_df["cohort"] == "Abiotic") & (traj_df["pathway"] == pw) & (traj_df["stress"] == st_match) & (traj_df["timepoint"] == tp)].iloc[0]
            ys.append(r["mean_z"])
            es.append(r["sem_z"])
        ax4c_l.errorbar(range(4), ys, yerr=es, marker="o", lw=1.8, capsize=3, color=col, label=lbl)
    ax4c_l.axhline(0, color="gray", ls=":", lw=0.8)
    ax4c_l.set_xticks(range(4))
    ax4c_l.set_xticklabels(tp_salt)
    ax4c_l.set_ylabel("Mean Pathway Z-score (± SEM)")
    ax4c_l.set_title("C1. Salt Time Course (0h → 48h)", fontsize=9.5, fontweight="bold")
    ax4c_l.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax4c_l.grid(True, ls=":", alpha=0.3)

    tp_cold = ["0h", "4h", "24h", "7d"]
    for pw, col, lbl in (
        ("Inulin_Fructan", "#27ae60", "Inulin / Fructan"),
        ("Cold_Ctrl_CBF_COR", "#16a085", "Cold CBF/COR Ctrl"),
        ("MVA_Isoprenoid", "#8e44ad", "MVA Precursors"),
        ("Rubber_CPT_SRPP", "#2980b9", "Rubber CPT/SRPP"),
    ):
        ys, es = [], []
        for tp in tp_cold:
            r = traj_df[(traj_df["cohort"] == "Cold") & (traj_df["pathway"] == pw) & (traj_df["timepoint"] == tp)].iloc[0]
            ys.append(r["mean_z"])
            es.append(r["sem_z"])
        ax4c_r.errorbar(range(4), ys, yerr=es, marker="o", lw=1.8, capsize=3, color=col, label=lbl)
    ax4c_r.axhline(0, color="gray", ls=":", lw=0.8)
    ax4c_r.set_xticks(range(4))
    ax4c_r.set_xticklabels(tp_cold)
    ax4c_r.set_title("C2. Cold Storage-Sugar Time Course (0h → 7d)", fontsize=9.5, fontweight="bold")
    ax4c_r.legend(loc="upper left", fontsize=7.0, frameon=True)
    ax4c_r.grid(True, ls=":", alpha=0.3)

    # Panel D: 1,000-Iteration Competitive Random-Gene-Set Permutation Nulls
    ax4d = fig4.add_subplot(gs4[1, 1])
    bins = np.linspace(-2.5, 2.5, 42)
    ax4d.hist(null_salt_rub, bins=bins, density=True, color="#95a5a6", alpha=0.45, edgecolor="white", label=f"Salt Rubber size-matched null (n={len(sets_abio['Rubber_CPT_SRPP'])}, 1,000 draws)")
    ax4d.hist(null_salt_mva, bins=bins, density=True, histtype="step", lw=1.3, color="#8e44ad", alpha=0.78, label=f"Salt MVA size-matched null (n={len(sets_abio['MVA_Isoprenoid'])}, 1,000 draws)")
    ax4d.hist(null_cold_inu, bins=bins, density=True, histtype="step", lw=1.3, color="#27ae60", alpha=0.78, label=f"Cold Inulin size-matched null (n={len(sets_cold['Inulin_Fructan'])}, 1,000 draws)")
    ax4d.axvline(obs_salt_rub, color="#2980b9", lw=2.3, ls="-", label=f"Salt Rubber CPT/SRPP: ΔZ={obs_salt_rub:+.2f} (perm p={r_salt_rub['perm_p_value']:.4f})")
    ax4d.axvline(obs_dr_rub, color="#d35400", lw=2.3, ls=":", label=f"Drought Rubber CPT/SRPP: ΔZ={obs_dr_rub:+.2f} (perm p={r_dr_rub['perm_p_value']:.4f})")
    ax4d.axvline(obs_salt_mva, color="#8e44ad", lw=2.3, ls="--", label=f"Salt MVA Isoprenoid: ΔZ={obs_salt_mva:+.2f} (perm p={r_salt_mva['perm_p_value']:.4f})")
    ax4d.axvline(obs_cold_inu, color="#27ae60", lw=2.3, ls="-.", label=f"Cold 7d Inulin/Fructan: ΔZ={obs_cold_inu:+.2f} (perm p={r_cold_inu['perm_p_value']:.4f})")
    ax4d.set_xlabel("Pathway Score Shift (ΔZ) vs. Random Gene Sets")
    ax4d.set_ylabel("Random Background Density")
    ax4d.set_xlim(-2.6, 2.7)
    ax4d.set_title("D. Observed Shifts vs. 1,000 Random Gene-Set Backgrounds", fontweight="bold")
    ax4d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=7.0, frameon=True)
    ax4d.grid(True, ls=":", alpha=0.3)

    fig4.suptitle(
        "Case Study 2: Rubber-Pathway Genes Under Abiotic Stress in Lettuce (n = 53)",
        y=0.98,
        fontsize=14,
        fontweight="bold",
    )
    fig4_path = out_dir / "Figure4_Lactuca_Laticifers.png"
    fig4.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close(fig4)

    # Direction used to be typed in here as
    # comparisons (delta_z > 0, delta_z <= 0, and one literal False). Those
    # predictions now live on the CS2A card, which is fingerprinted, and every
    # item reads its direction from there. Thresholds come from the card too.
    # Direction is read from delta_z; the size gate uses the gene set score's
    # Cohen's d (set_cohens_d), so these items are held to the same bar as every
    # other standardized effect. Multiplicity is corrected by
    # summarize_scorecard across all six items.
    def _card_score(key, p_verdict, observed, effect, extra_warnings=None):
        sc = score_against_card(card, key, p_verdict, observed, effect_size=effect,
                                effect_unit="cohens_d")
        return {
            "effect_size": sc["effect_size"],
            "effect_unit": "cohens_d",
            "direction_matches_h1": sc["direction_matches_h1"],
            "verdict": sc["verdict"],
            "warnings": list(extra_warnings or []) + sc["warnings"],
        }

    # Evidence Scorecard (all items strictly test H1: universal stress induction of rubber CPT/SRPP)
    ev_items = [
        EvidenceItem(
            modality="Transcriptomics (Salt)",
            test_name="Salt 48h Rubber CPT/SRPP Stress Induction (H1)",
            statistic_summary=f"ΔZ={r_salt_rub['delta_z']:+.2f}, Welch p={r_salt_rub['welch_p_value']:.4g}, perm p={r_salt_rub['perm_p_value']:.4f}",
            p_value=float(r_salt_rub["perm_p_value"]),
            fdr_q_value=float(r_salt_rub["perm_fdr_q"]),
            **_card_score("Rubber_CPT_SRPP", float(r_salt_rub["perm_p_value"]), float(r_salt_rub["delta_z"]), float(r_salt_rub["set_cohens_d"])),
        ),
        EvidenceItem(
            modality="Transcriptomics (Heat)",
            test_name="Heat 48h Rubber CPT/SRPP Stress Induction (H1)",
            statistic_summary=f"ΔZ={r_heat_rub['delta_z']:+.2f}, Welch p={r_heat_rub['welch_p_value']:.4g}, perm p={r_heat_rub['perm_p_value']:.4f}",
            p_value=float(r_heat_rub["perm_p_value"]),
            fdr_q_value=float(r_heat_rub["perm_fdr_q"]),
            **_card_score("Rubber_CPT_SRPP", float(r_heat_rub["perm_p_value"]), float(r_heat_rub["delta_z"]), float(r_heat_rub["set_cohens_d"])),
        ),
        EvidenceItem(
            modality="Transcriptomics (Cold)",
            test_name="Cold 7d Rubber CPT/SRPP Stress Induction (H1)",
            statistic_summary=f"ΔZ={r_cold_rub['delta_z']:+.2f}, Welch p={r_cold_rub['welch_p_value']:.4g}, perm p={r_cold_rub['perm_p_value']:.4f}",
            p_value=float(r_cold_rub["perm_p_value"]),
            fdr_q_value=float(r_cold_rub["perm_fdr_q"]),
            **_card_score("Rubber_CPT_SRPP", float(r_cold_rub["perm_p_value"]), float(r_cold_rub["delta_z"]), float(r_cold_rub["set_cohens_d"])),
        ),
        EvidenceItem(
            modality="Transcriptomics (Drought)",
            test_name="Drought 48h Rubber CPT/SRPP Stress Induction (H1)",
            statistic_summary=f"ΔZ={r_dr_rub['delta_z']:+.2f}, Welch p={r_dr_rub['welch_p_value']:.4g}, perm p={r_dr_rub['perm_p_value']:.4f}",
            p_value=float(r_dr_rub["perm_p_value"]),
            fdr_q_value=float(r_dr_rub["perm_fdr_q"]),
            **_card_score("Rubber_CPT_SRPP", float(r_dr_rub["perm_p_value"]), float(r_dr_rub["delta_z"]), float(r_dr_rub["set_cohens_d"])),
        ),
        EvidenceItem(
            modality="Transcriptomics (Salt MVA vs Terminal Uncoupling)",
            test_name="Salt 48h MVA Isoprenoid Surge Against Terminal Rubber Suppression",
            statistic_summary=(
                f"MVA ΔZ={r_salt_mva['delta_z']:+.2f} (perm p={r_salt_mva['perm_p_value']:.4f}) vs "
                f"Rubber ΔZ={r_salt_rub['delta_z']:+.2f} (perm p={r_salt_rub['perm_p_value']:.4f}); "
                f"STL Welch FDR={r_salt_stl['welch_fdr_q']:.4g} but perm p={r_salt_stl['perm_p_value']:.4f}"
            ),
            p_value=float(r_salt_mva["perm_p_value"]),
            fdr_q_value=float(r_salt_mva["perm_fdr_q"]),
            **_card_score(
                "Salt_MVA_minus_Rubber",
                float(r_salt_mva["perm_p_value"]),
                float(r_salt_mva["delta_z"] - r_salt_rub["delta_z"]),
                float(r_salt_mva["set_cohens_d"] - r_salt_rub["set_cohens_d"]),
                extra_warnings=[
                    f"Sample-level Welch FDR={r_salt_stl['welch_fdr_q']:.4g} for Sesquiterpene_Lactone fails competitive permutation (perm p={r_salt_stl['perm_p_value']:.4f}).",
                    "The p-value is the MVA set's own permutation p; it tests the MVA surge, "
                    "not the MVA minus rubber contrast that decides direction. A permutation "
                    "null for the contrast itself is not implemented. The effect is the "
                    "difference of the two sets' Cohen's d.",
                ],
            ),
        ),
        EvidenceItem(
            modality="Transcriptomics (Competing Cold Sink)",
            test_name="Cold 7d Inulin/Fructan Diversion (H2 competing sink; no H1 prediction)",
            statistic_summary=f"ΔZ={r_cold_inu['delta_z']:+.2f}, Welch p={r_cold_inu['welch_p_value']:.4g}, perm p={r_cold_inu['perm_p_value']:.4f}",
            p_value=float(r_cold_inu["perm_p_value"]),
            fdr_q_value=float(r_cold_inu["perm_fdr_q"]),
            **_card_score("Inulin_Fructan", float(r_cold_inu["perm_p_value"]), float(r_cold_inu["delta_z"]), float(r_cold_inu["set_cohens_d"])),
        ),
    ]
    scorecard = summarize_scorecard(card, ev_items)
    manifest = generate_manifest_json(
        card,
        {
            "module1_transcriptomics": {
                "source_type": "geo_cpm_table",
                "gse": "GSE241604",
                "n_samples_total": int(df_cold.shape[1] + df_abio.shape[1]),
                "annotation_source": "PLAZA_Dicots_5.0_lsa",
                "n_perm": 1000,
            }
        },
        scorecard=scorecard,
    )
    build_reproducibility_bundle(
        out_dir / "cs2a_reproducibility_bundle.zip",
        manifest,
        figures={"Figure4_Lactuca_Laticifers": fig4_path.read_bytes()},
        tables={
            "cs2a_qc": qc_df,
            "cs2a_pathway_permutation_stats": perm_df,
            "cs2a_cold_pathway_interaction": ols_cold_pw,
            "cs2a_longitudinal_trajectories": traj_df,
        },
    )

    summary = {
        "n_samples_cold": int(df_cold.shape[1]),
        "n_samples_abiotic": int(df_abio.shape[1]),
        "n_genes_cold": int(df_cold.shape[0]),
        "n_genes_abiotic": int(df_abio.shape[0]),
        "plaza_overlap_cold": int(len(set(df_cold.index.str.replace(r"\.\d+$", "", regex=True)) & set(desc_map.keys()))),
        "min_replicate_pearson_r": float(qc_df["min_pearson_r"].min()),
        "abiotic_pca_var_ratio": [float(vr_ab[0]), float(vr_ab[1])],
        "cold_2x2_fdr05_counts": {
            "genotype_pi284_vs_uc": int((ols_cold["fdr_a"] < 0.05).sum()),
            "cold_7d_vs_0h": int((ols_cold["fdr_b"] < 0.05).sum()),
            "interaction": int((ols_cold["fdr_ab"] < 0.05).sum()),
        },
        "cold_pathway_2x2": ols_cold_pw[["gene", "beta_a", "p_a", "beta_b", "p_b", "beta_ab", "p_ab", "fdr_ab"]].to_dict(orient="records"),
        "permutation_results": perm_df.to_dict(orient="records"),
        "overall_verdict": scorecard.overall_verdict,
        "pivot_recommendation": scorecard.pivot_recommendation,
    }
    (out_dir / "cs2a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
