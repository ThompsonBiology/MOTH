"""Card-driven scoring: test what the Hypothesis Card actually declares.

Before this module, each analytical tab built its own EvidenceItem from
whole-feature-set statistics: the smallest FDR q across every feature, the
largest unsigned Cohen's d, and a direction flag derived from `sig_n > 0`. None
of those is a property of the hypothesis. A card naming twelve marker genes was
scored on the behaviour of twenty thousand, and "we found something" stood in
for "it went the way we predicted".

The functions here score the sets and targets the card names, with the sign
kept, against the direction the card predicts, with the card's negative controls
checked. Whole-feature-set numbers remain useful as context and are reported in
`statistic_summary`, clearly labelled, rather than being passed off as the
hypothesis's own statistics.

Each function returns a list of EvidenceItem, one per declared set or target,
plus one context item. Where the card declares nothing to test, the list
contains only the context item, which scores Inconclusive and says what is
missing. A module that cannot test the hypothesis should say so.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from moth_omics.core.hypothesis import EvidenceItem, score_against_card, score_marker_set

__all__ = [
    "score_transcriptomics_against_card",
    "score_metabolite_targets_against_card",
    "score_spatial_against_card",
    "score_spatial_cohort_against_card",
    "differential_results_by_name",
    "context_item",
]


def context_item(modality: str, summary: str, note: str) -> EvidenceItem:
    """A descriptive, non-scoring record of what the module observed.

    Carries no verdict-bearing statistics: p_value, effect_size and
    direction_matches_h1 are all None, so it scores Inconclusive and cannot
    push the scorecard either way. Its purpose is to keep the whole-feature-set
    numbers visible in the export without letting them stand in for a test.
    """
    return EvidenceItem(
        modality=f"{modality} [context]",
        test_name="Whole-feature-set summary (not a test of H1)",
        statistic_summary=summary,
        p_value=None,
        fdr_q_value=None,
        effect_size=None,
        direction_matches_h1=None,
        verdict="Inconclusive",
        warnings=[note],
    )


def _perm_rows(perm_df: "pd.DataFrame") -> Dict[str, Dict[str, Any]]:
    """Index permutation output by pathway name."""
    if perm_df is None or perm_df.empty:
        return {}
    return {str(r["pathway"]): dict(r) for _, r in perm_df.iterrows()}


def score_transcriptomics_against_card(
    card,
    log_expr: "pd.DataFrame",
    group_a_cols: Sequence[str],
    group_b_cols: Sequence[str],
    n_perm: int = 1000,
    seed: int = 42,
    whole_set_summary: str = "",
) -> List[EvidenceItem]:
    """Score the card's marker gene sets with the correlation-adjusted null.

    The set-level p-value is `perm_p_value`, not the smallest q across all
    genes. The effect is `delta_z`, which keeps its sign, not the largest
    absolute Cohen's d. Direction is compared against `card.predicted_directions`.
    `card.negative_control_genes` are tested as their own set and a verdict of
    Supported is downgraded if they move.
    """
    from moth_omics.core.transcriptomics import test_pathway_permutation_null

    marker_sets: Dict[str, List[str]] = dict(card.marker_genes or {})
    items: List[EvidenceItem] = []

    if not marker_sets:
        items.append(context_item(
            "Bulk Transcriptomics",
            whole_set_summary or "no marker sets declared",
            "The Hypothesis Card declares no marker genes, so this module cannot "
            "test H1. Add marker_genes and predicted_directions to make it testable.",
        ))
        return items

    # Orientation guard. The scorer needs genes in
    # the rows. A samples x genes matrix used to pass straight through, find
    # none of the declared genes among the sample names, and score every set
    # Inconclusive with nothing louder than "check identifier format". That is
    # exactly what the upload path in app.py did. If the declared genes are in
    # the columns and not the rows, the matrix is transposed and the fact is
    # recorded on every item, rather than letting a whole module go quiet.
    orientation_note = None
    declared = {str(g) for genes in marker_sets.values() for g in genes}
    in_rows = len(declared & {str(i) for i in log_expr.index})
    in_cols = len(declared & {str(c) for c in log_expr.columns})
    if in_rows == 0 and in_cols > 0:
        log_expr = log_expr.T
        orientation_note = (
            f"Expression matrix arrived as samples x genes ({in_cols} declared "
            "marker genes found in its columns, none in its rows); transposed "
            "before scoring."
        )

    gene_sets = dict(marker_sets)
    controls = [g for g in (card.negative_control_genes or []) if g in log_expr.index]
    control_key = "__negative_controls__"
    if controls:
        gene_sets[control_key] = controls

    present = {k: [g for g in v if g in log_expr.index] for k, v in gene_sets.items()}
    usable = {k: v for k, v in present.items() if len(v) >= 2}

    perm = test_pathway_permutation_null(
        log_expr, usable, group_a_cols, group_b_cols, n_perm=n_perm, seed=seed
    ) if usable else None
    rows = _perm_rows(perm)

    control_result = None
    if control_key in rows:
        control_result = {"p_value": float(rows[control_key]["perm_p_value"])}

    for set_name, genes in marker_sets.items():
        found = present.get(set_name, [])
        if len(found) < 2:
            items.append(EvidenceItem(
                modality="Bulk Transcriptomics",
                test_name=f"Marker set '{set_name}' vs H1 prediction",
                statistic_summary=f"{len(found)}/{len(genes)} declared genes present in the matrix",
                p_value=None, fdr_q_value=None, effect_size=None,
                direction_matches_h1=None, verdict="Inconclusive",
                warnings=[f"Too few genes from '{set_name}' found to test "
                          f"({len(found)} of {len(genes)}); check identifier format."]
                         + ([orientation_note] if orientation_note else []),
            ))
            continue

        row = rows.get(set_name, {})
        p = float(row["perm_p_value"]) if "perm_p_value" in row else None
        dz = float(row["delta_z"]) if "delta_z" in row else None
        d = row.get("set_cohens_d")
        d = float(d) if d is not None and np.isfinite(float(d)) else None
        # Direction is read from delta_z; the size gate uses the set score's
        # Cohen's d, which has the same sign and a conventional scale.
        scored = score_against_card(
            card, set_name, p, observed=dz, effect_size=d,
            control_result=control_result, effect_unit="cohens_d",
        )

        vif = row.get("variance_inflation")
        rho = row.get("mean_intergene_corr")
        raw = row.get("perm_p_uncorrected")
        summary = (f"{len(found)}/{len(genes)} genes; delta_z={dz:+.3f}"
                   + (f" (set score d={d:+.2f})" if d is not None else "")
                   + f"; perm p={p:.4g}" if p is not None and dz is not None else "not tested")
        if vif is not None:
            summary += f" (uncorrected {raw:.4g}; mean inter-gene r={rho:.3f}, VIF={vif:.2f})"
        if scored["predicted_direction"]:
            summary += f"; H1 predicts {scored['predicted_direction']}"

        items.append(EvidenceItem(
            modality="Bulk Transcriptomics",
            test_name=f"Marker set '{set_name}' vs H1 prediction",
            statistic_summary=summary,
            p_value=scored["p_value"],
            fdr_q_value=float(row["perm_fdr_q"]) if "perm_fdr_q" in row else None,
            effect_size=scored["effect_size"],
            direction_matches_h1=scored["direction_matches_h1"],
            verdict=scored["verdict"],
            warnings=scored["warnings"] + ([orientation_note] if orientation_note else []),
            effect_unit="cohens_d",
        ))

    if whole_set_summary:
        items.append(context_item(
            "Bulk Transcriptomics", whole_set_summary,
            "Whole-transcriptome counts are reported for context. They are not a "
            "test of H1, which is scored on the card's marker sets above.",
        ))
    return items


def score_metabolite_targets_against_card(
    card,
    results: Dict[str, Dict[str, Any]],
    whole_set_summary: str = "",
) -> List[EvidenceItem]:
    """Score the card's metabolite targets.

    `results` maps a target name to a dict with `p_value` and a SIGNED
    `effect_size` (positive meaning higher in the first condition group).
    Direction is compared against `card.predicted_directions[target_name]`.
    """
    targets = list(card.metabolite_targets or [])
    items: List[EvidenceItem] = []

    if not targets:
        items.append(context_item(
            "Tabular Metabolomics", whole_set_summary or "no metabolite targets declared",
            "The Hypothesis Card declares no metabolite targets, so this module "
            "cannot test H1. Add metabolite_targets and predicted_directions.",
        ))
        return items

    for t in targets:
        name = str(t.get("name") or t.get("compound") or t.get("mz") or "unnamed")
        res = results.get(name) or {}
        p = res.get("p_value")
        eff = res.get("effect_size")
        unit = res.get("effect_unit", "unspecified")
        scored = score_marker_set(card, name, p, eff, res.get("control_result"), effect_unit=unit)
        summary = (f"{name}: effect={eff:+.3f}, p={p:.4g}"
                   if p is not None and eff is not None
                   else f"{name}: not measured in this dataset")
        if scored["predicted_direction"]:
            summary += f"; H1 predicts {scored['predicted_direction']}"
        items.append(EvidenceItem(
            modality="Tabular Metabolomics",
            test_name=f"Metabolite target '{name}' vs H1 prediction",
            statistic_summary=summary,
            p_value=scored["p_value"], fdr_q_value=res.get("fdr_q_value"),
            effect_size=scored["effect_size"],
            direction_matches_h1=scored["direction_matches_h1"],
            verdict=scored["verdict"], warnings=scored["warnings"],
            effect_unit=unit if eff is not None else None,
        ))

    if whole_set_summary:
        items.append(context_item(
            "Tabular Metabolomics", whole_set_summary,
            "Whole-matrix counts are context, not a test of H1.",
        ))
    return items


def score_spatial_against_card(
    card,
    stats_row: Dict[str, Any],
    target_name: str,
    whole_set_summary: str = "",
) -> List[EvidenceItem]:
    """Score spatial compartment enrichment against the card's prediction.

    Uses the log of the compartment enrichment ratio as a signed effect, so that
    enrichment is positive and depletion negative, and the block-permutation
    p-value as the statistic. Carries the underpowered flag into warnings.
    """
    ratio = stats_row.get("Compartment_Enrichment_Ratio")
    p = stats_row.get("BlockPerm_p")
    signed = float(np.log2(ratio)) if ratio and ratio > 0 else None

    warnings: List[str] = []
    if stats_row.get("BlockPerm_Underpowered"):
        warnings.append(
            f"Block permutation underpowered: {stats_row.get('BlockPerm_NBlocks')} blocks "
            f"at block size {stats_row.get('BlockPerm_BlockSize')} px. Treat as indicative."
        )

    scored = score_marker_set(card, target_name, p, signed, None, effect_unit="log2_ratio")
    scored["warnings"] = warnings + scored["warnings"]

    summary = (f"{target_name}: enrichment ratio={ratio:.2f}x "
               f"(log2={signed:+.2f}), block-perm p={p:.4g}"
               if ratio is not None and p is not None and signed is not None
               else f"{target_name}: not measured")
    if scored["predicted_direction"]:
        summary += f"; H1 predicts {scored['predicted_direction']}"

    items = [EvidenceItem(
        modality="Spatial MALDI-MSI",
        test_name=f"Compartment enrichment of '{target_name}' vs H1 prediction",
        statistic_summary=summary,
        p_value=scored["p_value"], fdr_q_value=None,
        effect_size=scored["effect_size"],
        direction_matches_h1=scored["direction_matches_h1"],
        verdict=scored["verdict"], warnings=scored["warnings"],
        effect_unit="log2_ratio" if signed is not None else None,
    )]
    if whole_set_summary:
        items.append(context_item("Spatial MALDI-MSI", whole_set_summary,
                                  "Slice-level summary, not a test of H1."))
    return items


def score_spatial_cohort_against_card(
    card,
    cohort_df: "pd.DataFrame",
    target_name: str,
    whole_set_summary: str = "",
) -> List[EvidenceItem]:
    """Score compartment enrichment across several slices as one test.

    Replaces the smallest block-permutation p
    across slices, which is the best of k tries and not a p-value for the
    cohort. One slice is scored exactly as score_spatial_against_card does.
    Several slices are combined by Stouffer's method on signed z-scores: each
    slice's two-sided block-permutation p becomes a z with the sign of its
    log2 enrichment ratio, and Z = sum(z) / sqrt(k). Slices that disagree in
    direction cancel rather than the strongest one winning.

    The effect is the mean log2 enrichment ratio, which is also what direction
    is read from. If the mean and the combined Z point opposite ways the slices
    disagree too much to call, and the item is scored Inconclusive.

    Stouffer's method assumes the slices are independent samples. Serial
    sections cut from one specimen are not, and that is said in the warnings.
    """
    from scipy.stats import norm

    rows = [] if cohort_df is None else cohort_df.to_dict("records")
    if len(rows) == 1:
        return score_spatial_against_card(card, rows[0], target_name, whole_set_summary)

    zs: List[float] = []
    logs: List[float] = []
    warnings: List[str] = []
    for i, r in enumerate(rows):
        ratio, p = r.get("Compartment_Enrichment_Ratio"), r.get("BlockPerm_p")
        if ratio is None or p is None or not (float(ratio) > 0) or not np.isfinite(float(p)):
            warnings.append(f"Slice {i + 1} has no usable ratio or p-value and was left out.")
            continue
        lr = float(np.log2(float(ratio)))
        p = min(max(float(p), 1e-300), 1.0)
        zs.append(float(np.sign(lr)) * float(norm.isf(p / 2.0)))
        logs.append(lr)
        if r.get("BlockPerm_Underpowered"):
            warnings.append(
                f"Slice {i + 1}: block permutation underpowered "
                f"({r.get('BlockPerm_NBlocks')} blocks). Treat as indicative."
            )

    k = len(zs)
    if k == 0:
        return [EvidenceItem(
            modality="Spatial MALDI-MSI",
            test_name=f"Compartment enrichment of '{target_name}' vs H1 prediction",
            statistic_summary=f"{target_name}: no usable slices",
            p_value=None, fdr_q_value=None, effect_size=None,
            direction_matches_h1=None, verdict="Inconclusive", warnings=warnings,
        )]

    Z = float(np.sum(zs) / np.sqrt(k))
    p_comb = float(2.0 * norm.sf(abs(Z)))
    mean_lr = float(np.mean(logs))
    scored = score_against_card(card, target_name, p_comb, observed=mean_lr, effect_size=mean_lr,
                                effect_unit="log2_ratio")
    warnings.append(
        f"Combined across {k} slices by Stouffer's method, which assumes the "
        "slices are independent samples; serial sections of one specimen are not."
    )
    if np.sign(Z) != np.sign(mean_lr) and Z != 0 and mean_lr != 0:
        scored["verdict"] = "Inconclusive"
        scored["direction_matches_h1"] = None
        warnings.append(
            "Slices disagree: the mean log2 ratio and the combined Z point in "
            "opposite directions, so no direction can be called."
        )

    summary = (f"{target_name}: mean log2 enrichment={mean_lr:+.2f} "
               f"(ratio {2 ** mean_lr:.2f}x) over {k} slices; Stouffer Z={Z:+.2f}, p={p_comb:.4g}")
    if scored["predicted_direction"]:
        summary += f"; H1 predicts {scored['predicted_direction']}"

    items = [EvidenceItem(
        modality="Spatial MALDI-MSI",
        test_name=f"Compartment enrichment of '{target_name}' vs H1 prediction",
        statistic_summary=summary,
        p_value=p_comb, fdr_q_value=None,
        effect_size=mean_lr,
        direction_matches_h1=scored["direction_matches_h1"],
        verdict=scored["verdict"],
        warnings=warnings + scored["warnings"],
        effect_unit="log2_ratio",
    )]
    if whole_set_summary:
        items.append(context_item("Spatial MALDI-MSI", whole_set_summary,
                                  "Slice-level summary, not a test of H1."))
    return items


def differential_results_by_name(
    diff_df: "pd.DataFrame",
    names: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Map declared target names onto a DE table.

    Returns the shape `score_metabolite_targets_against_card` expects:
    `{name: {"p_value", "fdr_q_value", "effect_size"}}`, with the effect kept
    SIGNED. A declared name that is absent from the table maps to an empty
    dict, which the scorer renders as "not measured in this dataset" rather
    than as a null result — the distinction between a target that was tested
    and found flat and one that was never measured at all.

    The feature label is looked for in the index first, then in whichever of
    the usual name columns the table carries, because the tabular loader
    accepts several vendor layouts.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if diff_df is None or getattr(diff_df, "empty", True):
        return out

    name_cols = [c for c in ("feature", "feature_id", "name", "compound",
                             "compound_name", "metabolite", "gene")
                 if c in diff_df.columns]

    def _row_for(label: str):
        if label in diff_df.index:
            return diff_df.loc[label]
        for col in name_cols:
            hit = diff_df[diff_df[col].astype(str) == str(label)]
            if not hit.empty:
                return hit.iloc[0]
        return None

    def _first(row, *candidates):
        for c in candidates:
            if c in row.index and pd.notna(row[c]):
                return float(row[c])
        return None

    for label in names:
        row = _row_for(str(label))
        if row is None:
            out[str(label)] = {}
            continue
        # Signed on purpose: the sign is the direction, and dropping it is the
        # defect this module exists to fix. The column it came from decides the
        # unit, and so which size threshold applies.
        effect, unit = None, None
        for col, col_unit in (("cohens_d", "cohens_d"), ("effect_size", "unspecified"),
                              ("log2fc", "log2_ratio"), ("log2FoldChange", "log2_ratio"),
                              ("logFC", "log2_ratio")):
            if col in row.index and pd.notna(row[col]):
                effect, unit = float(row[col]), col_unit
                break
        out[str(label)] = {
            "p_value": _first(row, "welch_p_value", "p_value", "pvalue", "p"),
            "fdr_q_value": _first(row, "fdr_q_value", "padj", "q_value", "qvalue"),
            "effect_size": effect,
            "effect_unit": unit or "unspecified",
        }
    return out
