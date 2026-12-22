"""Cross-modal integration (paired correlation, unpaired pathway concordance) and demo dataset."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from moth_omics.core.spatial_msi import SpatialIonCube


def _benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values for a sequence of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.ones(n, dtype=np.float64)
    finite_mask = np.isfinite(p)
    if not finite_mask.any():
        return out
    p_fin = p[finite_mask]
    m = len(p_fin)
    order = np.argsort(p_fin)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p_fin[order] * m / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_fin = np.empty(m, dtype=np.float64)
    q_fin[order] = q_sorted
    out[finite_mask] = q_fin
    return out


def run_paired_cross_modal_correlation(
    rna_matrix_df: pd.DataFrame,
    met_matrix_df: pd.DataFrame,
    method: str = "spearman",
    top_rna: Optional[int] = 25,
    top_met: Optional[int] = 25,
    max_pairs: Optional[int] = None,
) -> pd.DataFrame:
    """Compute pairwise gene-metabolite correlations across shared sample IDs.

    Parameters
    ----------
    rna_matrix_df : pd.DataFrame
        Samples (rows) x genes/transcripts (columns).
    met_matrix_df : pd.DataFrame
        Samples (rows) x metabolites/features (columns).
    method : {'spearman', 'pearson'}
        Correlation statistic.
    top_rna, top_met : int or None
        Keep top-N highest-variance features per modality before pairwise testing.
    max_pairs : int or None
        Optional cap on returned rows (sorted by descending ``|r|``).
    """
    rna_idx = {str(s): s for s in rna_matrix_df.index}
    met_idx = {str(s): s for s in met_matrix_df.index}
    shared_str = [s for s in rna_idx if s in met_idx]
    if len(shared_str) < 3:
        raise ValueError(
            f"Paired cross-modal correlation requires >= 3 overlapping sample IDs; found {len(shared_str)}."
        )

    rna_sub = rna_matrix_df.loc[[rna_idx[s] for s in shared_str]].apply(pd.to_numeric, errors="coerce")
    met_sub = met_matrix_df.loc[[met_idx[s] for s in shared_str]].apply(pd.to_numeric, errors="coerce")
    rna_sub.index = shared_str
    met_sub.index = shared_str

    rna_sub = rna_sub.loc[:, rna_sub.var(axis=0, ddof=1).fillna(0.0) > 1e-12]
    met_sub = met_sub.loc[:, met_sub.var(axis=0, ddof=1).fillna(0.0) > 1e-12]
    if rna_sub.empty or met_sub.empty:
        raise ValueError("One modality has no variable numeric features across shared samples.")

    if top_rna is not None and rna_sub.shape[1] > int(top_rna):
        keep_r = rna_sub.var(axis=0, ddof=1).sort_values(ascending=False).head(int(top_rna)).index
        rna_sub = rna_sub[keep_r]
    if top_met is not None and met_sub.shape[1] > int(top_met):
        keep_m = met_sub.var(axis=0, ddof=1).sort_values(ascending=False).head(int(top_met)).index
        met_sub = met_sub[keep_m]

    method_norm = str(method).strip().lower()
    if method_norm not in ("spearman", "pearson"):
        raise ValueError(f"Unsupported correlation method {method!r}; use 'spearman' or 'pearson'.")

    rows: List[Dict[str, Any]] = []
    for g in rna_sub.columns:
        x_all = rna_sub[g].to_numpy(dtype=np.float64)
        for m_name in met_sub.columns:
            y_all = met_sub[m_name].to_numpy(dtype=np.float64)
            valid = np.isfinite(x_all) & np.isfinite(y_all)
            if valid.sum() < 3:
                continue
            xv, yv = x_all[valid], y_all[valid]
            if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
                continue
            if method_norm == "spearman":
                r_val, p_val = stats.spearmanr(xv, yv)
            else:
                r_val, p_val = stats.pearsonr(xv, yv)
            if not np.isfinite(r_val):
                continue
            rows.append(
                {
                    "gene": str(g),
                    "metabolite": str(m_name),
                    "r": float(r_val),
                    "abs_r": float(abs(r_val)),
                    "p_value": float(p_val) if np.isfinite(p_val) else 1.0,
                    "n_samples": int(valid.sum()),
                    "method": method_norm,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["gene", "metabolite", "r", "abs_r", "p_value", "fdr", "n_samples", "method"])

    res_df = pd.DataFrame(rows)
    res_df["fdr"] = _benjamini_hochberg(res_df["p_value"].to_numpy())
    res_df = res_df.sort_values(["abs_r", "p_value"], ascending=[False, True]).reset_index(drop=True)
    if max_pairs is not None and len(res_df) > int(max_pairs):
        res_df = res_df.head(int(max_pairs)).reset_index(drop=True)
    return res_df


def plot_cross_modal_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str = "Cross-Modal Gene vs. Metabolite Correlation",
    top_n_genes: int = 20,
    top_n_metabolites: int = 20,
) -> plt.Figure:
    """Plot a publication-ready heatmap of paired gene-metabolite correlation coefficients."""
    if corr_df.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No finite correlations to plot", ha="center", va="center")
        ax.axis("off")
        return fig

    top_genes = (
        corr_df.groupby("gene")["abs_r"].max().sort_values(ascending=False).head(int(top_n_genes)).index.tolist()
    )
    top_mets = (
        corr_df.groupby("metabolite")["abs_r"].max().sort_values(ascending=False).head(int(top_n_metabolites)).index.tolist()
    )
    sub = corr_df[corr_df["gene"].isin(top_genes) & corr_df["metabolite"].isin(top_mets)]
    mat = sub.pivot_table(index="gene", columns="metabolite", values="r", aggfunc="mean").fillna(0.0)
    # Order rows/cols cleanly by dominant signed correlation
    row_order = mat.mean(axis=1).sort_values(ascending=False).index
    col_order = mat.mean(axis=0).sort_values(ascending=False).index
    mat = mat.loc[row_order, col_order]

    fig_w = max(7.0, min(14.0, mat.shape[1] * 0.45 + 3.0))
    fig_h = max(5.0, min(12.0, mat.shape[0] * 0.35 + 2.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.35,
        linecolor="#EAEAEA",
        cbar_kws={"label": f"Correlation ({corr_df['method'].iloc[0]})"},
        ax=ax,
    )
    ax.set_title(title, fontweight="bold", fontsize=12, pad=10)
    ax.set_xlabel("Metabolite / Lipid Feature")
    ax.set_ylabel("Gene / Transcript")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def plot_paired_scatter(
    rna_matrix_df: pd.DataFrame,
    met_matrix_df: pd.DataFrame,
    gene: str,
    metabolite: str,
    metadata_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    method: str = "spearman",
) -> plt.Figure:
    """Plot a per-sample scatter with regression trendline for one gene vs. one metabolite."""
    rna_idx = {str(s): s for s in rna_matrix_df.index}
    met_idx = {str(s): s for s in met_matrix_df.index}
    shared = [s for s in rna_idx if s in met_idx]
    if len(shared) < 3:
        raise ValueError(f"Need >= 3 shared samples for scatter; found {len(shared)}.")
    if gene not in rna_matrix_df.columns or metabolite not in met_matrix_df.columns:
        raise KeyError(f"Feature not found: gene={gene!r} or metabolite={metabolite!r}.")

    x = pd.to_numeric(rna_matrix_df.loc[[rna_idx[s] for s in shared], gene], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(met_matrix_df.loc[[met_idx[s] for s in shared], metabolite], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    shared_v = [s for s, ok in zip(shared, valid) if ok]

    r_val, p_val = (
        stats.spearmanr(xv, yv) if str(method).lower() == "spearman" else stats.pearsonr(xv, yv)
    )

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    if metadata_df is not None and group_col and group_col in metadata_df.columns:
        groups = [str(metadata_df.loc[s, group_col]) if s in metadata_df.index else "Other" for s in shared_v]
        uniq = sorted(set(groups))
        pal = sns.color_palette("tab10", n_colors=max(len(uniq), 3))
        for i, grp in enumerate(uniq):
            mask = np.array([g == grp for g in groups])
            ax.scatter(xv[mask], yv[mask], s=58, alpha=0.88, color=pal[i], label=grp, edgecolors="white", linewidth=0.6)
        ax.legend(title=group_col, frameon=True, fontsize=8)
    else:
        ax.scatter(xv, yv, s=58, alpha=0.88, color="#1F77B4", edgecolors="white", linewidth=0.6)

    if len(xv) >= 3 and np.std(xv) > 1e-12:
        slope, intercept = np.polyfit(xv, yv, 1)
        xline = np.linspace(float(xv.min()), float(xv.max()), 100)
        ax.plot(xline, slope * xline + intercept, color="#222222", linestyle="--", linewidth=1.3)

    ax.set_xlabel(f"{gene} (RNA)")
    ax.set_ylabel(f"{metabolite} (MS)")
    ax.set_title(
        f"{gene} vs. {metabolite}\n{method.capitalize()} r = {r_val:.3f}, p = {p_val:.3e} (n={len(xv)})",
        fontweight="bold",
        fontsize=11,
    )
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    return fig


DEFAULT_PATHWAY_RULES: Dict[str, Dict[str, Sequence[str]]] = {
    "Glycolysis & Lactate Axis": {
        "genes": ("hk1", "hk2", "gpi", "pfkm", "pfkp", "aldoa", "gapdh", "pgk1", "eno1", "pkm", "ldha", "slc2a1", "glut1"),
        "metabolites": ("glucose", "lactate", "pyruvate", "glucose-6-phosphate", "fructose-1,6-bisphosphate", "phosphoenolpyruvate"),
    },
    "TCA Cycle & Organic Acids": {
        "genes": ("cs", "aco1", "aco2", "idh1", "idh2", "ogdh", "sdha", "sdhb", "fh", "mdh1", "mdh2"),
        "metabolites": ("citrate", "citric acid", "isocitrate", "alpha-ketoglutarate", "succinate", "succinic acid", "fumarate", "malate", "malic acid"),
    },
    "MVA / Terpenoid & Sterol": {
        "genes": ("hmgcr", "hmgs", "hmgcs1", "mvk", "pmvk", "mvd", "fdps", "fps", "gpps", "ggps", "sqle", "sqs", "cas1", "lupeol", "rubber"),
        "metabolites": ("mevalonate", "farnesol", "squalene", "parthenolide", "argentatin", "guayulin", "15-norargentone", "bisabolol", "lupeol", "amyrin", "sitosterol", "cholesterol", "lanosterol", "cycloartenol"),
    },
    "Phenylpropanoid & Flavonoid": {
        "genes": ("pal", "pal1", "pal2", "c4h", "4cl", "chs", "chi", "f3h", "dfr", "fls", "comt", "ccoaomt"),
        "metabolites": ("cinnamic acid", "coumaric acid", "caffeic acid", "ferulic acid", "chlorogenic acid", "p-anisic acid", "anisic acid", "quercetin", "kaempferol", "apigenin", "luteolin", "naringenin", "rutin"),
    },
    "Purine & Nucleotide Salvage": {
        "genes": ("hprt1", "hprt", "aprt", "xpa", "xdh", "pnp", "ada", "ada2", "nt5e", "cd73", "impdh1", "impdh2"),
        "metabolites": ("hypoxanthine", "xanthine", "inosine", "adenosine", "amp", "gmp", "uric acid", "allantoin", "guanosine"),
    },
    "Sulfur & Glutathione Redox": {
        "genes": ("gclc", "gclm", "gss", "gsr", "gpx1", "gpx4", "slc7a11", "cth", "cbs", "gst"),
        "metabolites": ("glutathione", "gsh", "gssg", "taurine", "cysteine", "cystine", "methionine", "homocysteine", "s-adenosylmethionine"),
    },
    "Fatty Acid & Lipid Remodeling": {
        "genes": ("fasn", "acaca", "scd", "elovl", "cpt1a", "cpt2", "acadm", "lpl", "pla2", "lpcat", "dga1", "dgat"),
        "metabolites": ("palmitate", "palmitic acid", "oleate", "oleic acid", "linoleate", "linoleic acid", "arachidonate", "arachidonic acid", "stearic acid", "lpc", "lysophosphatidylcholine", "ceramide", "sphingomyelin"),
    },
    "Amino Acid & Nitrogen": {
        "genes": ("gls", "gls2", "glud1", "glul", "asns", "ass1", "arg1", "oat", "bcat1", "psat1"),
        "metabolites": ("glutamine", "glutamate", "glutamic acid", "asparagine", "aspartate", "arginine", "proline", "alanine", "serine", "glycine", "valine", "leucine", "isoleucine"),
    },
}


def _compile_token_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token.strip().lower())
    if len(token.strip()) <= 5 or token.strip().isalnum():
        return re.compile(rf"(?<![a-z0-9]){escaped}(?:[0-9a-z]*\b|\b)", re.IGNORECASE) if len(token.strip()) <= 4 else re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


def _match_rule_tokens(series: pd.Series, tokens: Sequence[str]) -> pd.Series:
    patterns = [re.compile(rf"(?<![a-z0-9]){re.escape(t.lower())}(?![a-z0-9])", re.IGNORECASE) if len(t) <= 5 else re.compile(re.escape(t.lower()), re.IGNORECASE) for t in tokens]
    return series.astype(str).apply(lambda val: any(p.search(val) for p in patterns))


def run_unpaired_pathway_concordance(
    rna_de_df: pd.DataFrame,
    met_de_df: pd.DataFrame,
    pathway_rules: Optional[Dict[str, Dict[str, Sequence[str]]]] = None,
    gene_col: Optional[str] = None,
    gene_lfc_col: Optional[str] = None,
    met_col: Optional[str] = None,
    met_lfc_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compare biological pathway log2FC directionality between unpaired RNA-seq and metabolomics DE tables."""
    rules = pathway_rules or DEFAULT_PATHWAY_RULES

    def _pick(df: pd.DataFrame, candidates: Sequence[str], preferred: Optional[str]) -> Optional[str]:
        if preferred and preferred in df.columns:
            return preferred
        low = {str(c).strip().lower(): c for c in df.columns}
        for c in candidates:
            if c in low:
                return low[c]
        return None

    g_col = _pick(rna_de_df, ("gene", "gene_symbol", "symbol", "names", "feature", "id"), gene_col)
    gl_col = _pick(rna_de_df, ("log2fc", "log2foldchange", "logfc", "lfc", "slope"), gene_lfc_col)
    m_col = _pick(met_de_df, ("feature", "compound_name", "compound", "metabolite", "name"), met_col)
    ml_col = _pick(met_de_df, ("log2fc", "log2foldchange", "logfc", "lfc", "slope"), met_lfc_col)

    if gl_col is None:
        raise ValueError("Could not locate a log2 fold-change column in rna_de_df.")
    if ml_col is None:
        raise ValueError("Could not locate a log2 fold-change column in met_de_df.")

    rna_names = rna_de_df[g_col].astype(str) if g_col else pd.Series(rna_de_df.index.astype(str), index=rna_de_df.index)
    met_names = met_de_df[m_col].astype(str) if m_col else pd.Series(met_de_df.index.astype(str), index=met_de_df.index)
    rna_lfc = pd.to_numeric(rna_de_df[gl_col], errors="coerce")
    met_lfc = pd.to_numeric(met_de_df[ml_col], errors="coerce")

    rows: List[Dict[str, Any]] = []
    for pathway, spec in rules.items():
        g_tokens = spec.get("genes", ())
        m_tokens = spec.get("metabolites", ())
        g_mask = _match_rule_tokens(rna_names, g_tokens) & rna_lfc.notna()
        m_mask = _match_rule_tokens(met_names, m_tokens) & met_lfc.notna()
        n_g = int(g_mask.sum())
        n_m = int(m_mask.sum())
        if n_g == 0 and n_m == 0:
            continue

        r_mean = float(rna_lfc[g_mask].mean()) if n_g > 0 else float("nan")
        m_mean = float(met_lfc[m_mask].mean()) if n_m > 0 else float("nan")
        both = (n_g > 0) and (n_m > 0)
        if not both:
            concordance = "Single-Layer Only"
            conc_flag = False
        elif r_mean > 0 and m_mean > 0:
            concordance = "Concordant Up"
            conc_flag = True
        elif r_mean < 0 and m_mean < 0:
            concordance = "Concordant Down"
            conc_flag = True
        elif r_mean >= 0 and m_mean < 0:
            concordance = "Discordant (RNA Up / Met Down)"
            conc_flag = False
        else:
            concordance = "Discordant (RNA Down / Met Up)"
            conc_flag = False

        top_g = ", ".join(rna_names[g_mask].head(5).tolist())
        top_m = ", ".join(met_names[m_mask].head(5).tolist())
        rows.append(
            {
                "pathway": pathway,
                "n_genes": n_g,
                "rna_mean_lfc": r_mean,
                "n_metabolites": n_m,
                "met_mean_lfc": m_mean,
                "concordance": concordance,
                "concordant_flag": conc_flag,
                "top_genes": top_g,
                "top_metabolites": top_m,
            }
        )

    out_cols = [
        "pathway", "n_genes", "rna_mean_lfc", "n_metabolites", "met_mean_lfc",
        "concordance", "concordant_flag", "top_genes", "top_metabolites",
    ]
    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(rows, columns=out_cols).sort_values(["concordant_flag", "n_genes", "n_metabolites"], ascending=[False, False, False]).reset_index(drop=True)


def plot_unpaired_concordance_quadrant(
    conc_df: pd.DataFrame,
    title: str = "Cross-Modal Unpaired Pathway Concordance",
) -> plt.Figure:
    """Plot a 4-quadrant RNA mean log2FC vs. Metabolite mean log2FC pathway map."""
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    both = conc_df.dropna(subset=["rna_mean_lfc", "met_mean_lfc"]).copy()
    if both.empty:
        ax.text(0.5, 0.5, "No pathways matched in both RNA and Metabolomics tables", ha="center", va="center")
        ax.axis("off")
        return fig

    xmax = max(1.0, float(both["rna_mean_lfc"].abs().max()) * 1.25)
    ymax = max(1.0, float(both["met_mean_lfc"].abs().max()) * 1.25)
    ax.axvspan(0, xmax, ymin=0.5, ymax=1.0, color="#E8F5E9", alpha=0.45)
    ax.axvspan(-xmax, 0, ymin=0.0, ymax=0.5, color="#E3F2FD", alpha=0.45)
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)

    palette = {
        "Concordant Up": "#2E7D32",
        "Concordant Down": "#1565C0",
        "Discordant (RNA Up / Met Down)": "#E65100",
        "Discordant (RNA Down / Met Up)": "#8E24AA",
    }
    for _, row in both.iterrows():
        c = palette.get(row["concordance"], "#555555")
        sz = max(70, min(360, (int(row["n_genes"]) + int(row["n_metabolites"])) * 22))
        ax.scatter(row["rna_mean_lfc"], row["met_mean_lfc"], s=sz, color=c, alpha=0.88, edgecolors="white", linewidth=1.0, zorder=3)
        ax.annotate(
            row["pathway"],
            (row["rna_mean_lfc"], row["met_mean_lfc"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            fontweight="bold",
            color="#222222",
        )

    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-ymax, ymax)
    ax.set_xlabel("RNA-seq Pathway Mean log2FC")
    ax.set_ylabel("Metabolomics Pathway Mean log2FC")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    return fig


def generate_synthetic_demo_bundle(seed: int = 42) -> Dict[str, Any]:
    """Build a complete paired multi-omic demo dataset (RNA, vendor LC-MS with QC traps, metadata, and MALDI cube)."""
    rng = np.random.default_rng(seed)
    conditions = ["Control"] * 6 + ["Treated"] * 6
    genotypes = ["WT", "WT", "WT", "Mutant", "Mutant", "Mutant"] * 2
    replicates = [1, 2, 3, 1, 2, 3] * 2
    samples = [f"{cond}_{geno}_{rep}" for cond, geno, rep in zip(conditions, genotypes, replicates)]

    metadata_df = pd.DataFrame(
        {
            "Group": conditions,
            "Condition": conditions,
            "Genotype": genotypes,
            "Replicate": replicates,
        },
        index=pd.Index(samples, name="Sample"),
    )

    is_treated = np.array([1.0 if c == "Treated" else 0.0 for c in conditions])
    is_mutant = np.array([1.0 if g == "Mutant" else 0.0 for g in genotypes])

    # Latent biological axes shared between transcriptome and metabolome
    latent_glyc = 1.6 * is_treated + rng.normal(0.0, 0.25, size=12)
    latent_mva = -1.5 * is_treated + rng.normal(0.0, 0.25, size=12)
    # Treatment suppression strengthened from -0.6
    # to -1.4. The genotype term is unchanged, so the two-factor structure this
    # arm exists to demonstrate is intact; what changes is that the suppression
    # is now large enough to be detected against it. At -0.6 the phenylpropanoid
    # arm moved opposite to H1's prediction but never significantly, so the demo
    # could produce Supported and Inconclusive verdicts but never a Refuted one,
    # and the tool's central capability was invisible in its own demonstration.
    latent_phen = 1.2 * is_mutant - 1.4 * is_treated + rng.normal(0.0, 0.25, size=12)

    # 80-gene RNA count matrix (genes x samples)
    glyc_genes = ["HK2", "PFKM", "ALDOA", "GAPDH", "PGK1", "ENO1", "PKM", "LDHA", "SLC2A1", "PDK1"]
    mva_genes = ["HMGCR", "HMGS", "MVK", "PMVK", "MVD", "FDPS", "GPPS", "GGPS", "SQLE", "CAS1"]
    phen_genes = ["PAL1", "C4H", "4CL", "CHS", "CHI", "F3H", "FLS", "COMT", "DFR", "CCOAOMT"]
    other_genes = [f"HOUSEKEEP_{i:02d}" for i in range(1, 51)]
    all_genes = glyc_genes + mva_genes + phen_genes + other_genes

    rna_mat = np.zeros((len(all_genes), 12), dtype=np.int64)
    for idx, g in enumerate(all_genes):
        base = rng.uniform(5.5, 8.0)
        if g in glyc_genes:
            log_expr = base + 0.9 * latent_glyc + rng.normal(0.0, 0.22, size=12)
        elif g in mva_genes:
            log_expr = base + 0.85 * latent_mva + rng.normal(0.0, 0.22, size=12)
        elif g in phen_genes:
            log_expr = base + 0.85 * latent_phen + rng.normal(0.0, 0.22, size=12)
        else:
            log_expr = base + rng.normal(0.0, 0.25, size=12)
        counts = np.clip(np.round(np.exp(log_expr)), 5, None).astype(np.int64)
        rna_mat[idx, :] = counts
    rna_counts_df = pd.DataFrame(rna_mat, index=pd.Index(all_genes, name="Gene"), columns=samples)

    # 45-feature vendor LC-MS table (features as rows, including 4 planted QC traps)
    endo_specs: List[Tuple[str, str, float, float, float, float, str, np.ndarray]] = [
        ("Lactate", "C3H6O3", 89.0244, 1.4, 0.8, 92.0, "KEGG:C00186", latent_glyc),
        ("Glucose", "C6H12O6", 179.0561, 2.1, -1.1, 90.0, "KEGG:C00031", -0.9 * latent_glyc),
        ("Pyruvate", "C3H4O3", 87.0088, 1.7, 1.2, 86.0, "KEGG:C00022", 0.8 * latent_glyc),
        ("Citric acid", "C6H8O7", 191.0197, 2.6, 0.9, 89.0, "KEGG:C00158", 0.5 * latent_glyc),
        ("Malic acid", "C4H6O5", 133.0142, 2.0, -0.6, 87.0, "KEGG:C00149", 0.6 * latent_glyc),
        ("Parthenolide", "C15H20O3", 249.1485, 8.4, 1.1, 91.0, "LOTUS:LTS001", latent_mva),
        ("Guayulin A", "C24H30O4", 383.2217, 11.2, 1.5, 84.0, "LOTUS:LTS002", 0.9 * latent_mva),
        ("Argentatin A", "C30H48O4", 473.3625, 13.8, -0.9, 88.0, "LOTUS:LTS003", 0.85 * latent_mva),
        ("15-Norargentone", "C14H20O2", 221.1536, 9.6, 1.4, 83.0, "LOTUS:LTS004", 0.8 * latent_mva),
        ("Beta-sitosterol", "C29H50O", 415.3934, 15.1, 2.0, 82.0, "KEGG:C01753", 0.75 * latent_mva),
        ("Kaempferol", "C15H10O6", 287.0550, 7.2, 0.7, 94.0, "KEGG:C05903", latent_phen),
        ("Quercetin", "C15H10O7", 303.0499, 6.8, -0.5, 95.0, "KEGG:C00389", 0.9 * latent_phen),
        ("p-Anisic acid", "C8H8O3", 153.0546, 5.4, 1.2, 88.0, "LOTUS:LTS005", 0.8 * latent_phen),
        ("Chlorogenic acid", "C16H18O9", 355.1024, 5.9, -1.0, 91.0, "KEGG:C00852", 0.75 * latent_phen),
        ("Ferulic acid", "C10H10O4", 195.0652, 6.3, 0.9, 85.0, "KEGG:C01494", 0.7 * latent_phen),
        ("Hypoxanthine", "C5H4N4O", 137.0458, 2.4, 0.4, 89.0, "KEGG:C00262", -0.6 * latent_mva),
        ("Glutathione", "C10H17N3O6S", 308.0911, 2.9, -0.8, 90.0, "KEGG:C00051", -0.5 * latent_glyc),
        ("Palmitic acid", "C16H32O2", 255.2330, 12.6, 1.3, 86.0, "KEGG:C00249", 0.4 * latent_mva),
        ("Linoleic acid", "C18H32O2", 279.2330, 13.0, -1.4, 87.0, "KEGG:C01595", 0.5 * latent_mva),
        ("Glutamine", "C5H10N2O3", 147.0764, 1.9, 0.6, 93.0, "KEGG:C00064", -0.4 * latent_glyc),
    ]
    traps: List[Tuple[str, str, float, float, float, float, str, np.ndarray]] = [
        ("Lenalidomide", "C13H13N3O3", 260.1030, 6.1, 21.4, 0.0, "HMDB0015058", 2.2 * is_treated),
        ("Fluticasone propionate", "C25H31F3O5S", 501.1917, 10.5, 1.8, 88.0, "HMDB0014830", 1.1 * is_treated),
        ("Taurocholic acid", "C26H45NO7S", 516.2990, 9.1, 1.2, 82.0, "HMDB0000036", 1.0 * is_treated),
        ("Putative Sugar Isomer X", "C12H22O11", 343.1235, 3.2, 12.8, 18.0, "HMDB0000258", -1.1 * is_treated),
    ]
    bg_specs: List[Tuple[str, str, float, float, float, float, str, np.ndarray]] = []
    for k in range(1, 22):
        bg_specs.append(
            (
                f"Endogenous_Met_{k:02d}",
                "C10H16O2",
                168.1150 + k * 5.0,
                4.0 + k * 0.4,
                float(rng.uniform(-2.8, 2.8)),
                float(rng.uniform(74.0, 95.0)),
                f"KEGG:C{10000 + k:05d}",
                rng.normal(0.0, 0.35, size=12),
            )
        )

    all_rows = endo_specs + traps + bg_specs
    vendor_records: List[Dict[str, Any]] = []
    for name, form, mz, rt, ppm, mzc, db_id, signal in all_rows:
        rec: Dict[str, Any] = {
            "Compound_name": name,
            "Formula": form,
            "m/z": round(mz, 4),
            "RT": round(rt, 2),
            "Delta_ppm": round(ppm, 2),
            "mzCloud_Best_Match": round(mzc, 1),
            "HMDB": db_id,
        }
        intensities = np.exp(10.0 + 0.55 * signal + rng.normal(0.0, 0.16, size=12))
        for s_name, val in zip(samples, intensities):
            rec[s_name] = round(float(val), 2)
        vendor_records.append(rec)

    met_vendor_df = pd.DataFrame(vendor_records)

    # 24x24 synthetic MALDI-MSI SpatialIonCube (reference center zone vs treated shell compartment)
    h, w = 24, 24
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((yy - 11.5) ** 2 + (xx - 11.5) ** 2)
    tissue = dist <= 10.2
    core_ref = dist <= 5.0
    shell_target = (dist > 5.0) & (dist <= 9.0)

    ref_ion = np.where(tissue, 0.25 + 1.8 * core_ref.astype(np.float64) + rng.uniform(0.0, 0.15, size=(h, w)), 0.0)
    target_ion = np.where(tissue, 0.20 + 2.1 * shell_target.astype(np.float64) + rng.uniform(0.0, 0.15, size=(h, w)), 0.0)
    stress_ion = np.where(tissue, 0.30 + 1.4 * np.exp(-dist / 5.5) + rng.uniform(0.0, 0.15, size=(h, w)), 0.0)
    tic = np.where(tissue, 1.0 + 0.2 * rng.uniform(0.0, 1.0, size=(h, w)), 0.0)

    mz_axis = np.linspace(120.0, 820.0, 200)
    spec_pos = rng.uniform(0.5, 4.0, size=200)
    spec_pos[40] += 85.0
    spec_pos[110] += 60.0
    spec_neg = rng.uniform(0.5, 4.0, size=200)
    spec_neg[25] += 70.0
    spec_neg[95] += 55.0

    msi_cube = SpatialIonCube(
        sample_id="Demo_Tissue_Slice_01",
        source="synthetic_demo",
        pos_shape=(h, w),
        neg_shape=(h, w),
        ions={
            "Reference_Ion": ref_ion,
            "Target_Ion": target_ion,
            "Stress_Marker_Ion": stress_ion,
        },
        polarities={
            "Reference_Ion": "pos",
            "Target_Ion": "pos",
            "Stress_Marker_Ion": "neg",
        },
        target_mzs={
            "Reference_Ion": 287.0550,
            "Target_Ion": 249.1485,
            "Stress_Marker_Ion": 135.0309,
        },
        tic_pos=tic,
        tic_neg=tic,
        mean_mz_pos=mz_axis,
        mean_int_pos=spec_pos,
        mean_mz_neg=mz_axis,
        mean_int_neg=spec_neg,
        metadata={"demo": True, "normalization": "TIC"},
    )

    return {
        "rna_counts_df": rna_counts_df,
        "met_vendor_df": met_vendor_df,
        "metadata_df": metadata_df,
        "msi_cube": msi_cube,
    }
