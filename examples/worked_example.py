"""Worked MOTH example: one hypothesis, two modalities that disagree.

Run:  python worked_example.py
"""
import sys, os, numpy as np, pandas as pd

from moth_omics.core.hypothesis import (
    HypothesisCard, EvidenceItem, adjudicate_evidence, summarize_scorecard)
from moth_omics.core.transcriptomics import test_pathway_permutation_null
from moth_omics.core.spatial_msi import spatial_block_permutation_test

# ---------------------------------------------------------------- the card
card = HypothesisCard(
    id="HYPOXIA-01",
    title="Hypoxic cores run on glycolysis and pool lactate",
    domain="tumor metabolism",
    h1_statement=("In hypoxic tumor cores, glycolytic genes are upregulated "
                  "relative to the normoxic rim, and lactate accumulates in the core."),
    h0_or_h2_statement=("Lactate in the core reflects necrotic debris and passive "
                        "pooling, not active glycolytic flux."),
    null_models=["gene-label permutation", "spatial block permutation"],
    target_compartments=["hypoxic_core"],
    condition_groups={"core": [f"core_{i}" for i in range(6)],
                      "rim":  [f"rim_{i}"  for i in range(6)]},
    marker_genes=["LDHA","SLC2A1","PGK1","HK2","CA9","PFKFB3","ALDOA","ENO1"],
    negative_control_genes=["RPL13A","TBP","PPIA","SDHA","YWHAZ"],
    metabolite_targets=[{"name":"lactate","mz":89.0244,"adduct":"[M-H]-"}],
    exclusion_markers=[],
    gating_thresholds={"alpha":0.05,"min_effect":0.2},
    notes="Synthetic data; illustrates the scoring path only.",
)

rng = np.random.default_rng(7)
core = card.condition_groups["core"]; rim = card.condition_groups["rim"]
cols = core + rim

# ------------------------------------------- modality 1: transcriptomics
# Glycolytic genes genuinely up in core, and co-regulated (shared factor).
bg = pd.DataFrame(rng.normal(0,1,(400,12)),
                  index=[f"BG{i}" for i in range(400)], columns=cols)
shared = rng.normal(0,0.8,12)                       # co-regulation
mk = pd.DataFrame([shared + rng.normal(0,0.6,12) for _ in card.marker_genes],
                  index=card.marker_genes, columns=cols)
mk[core] += 1.6                                     # the planted effect
nc = pd.DataFrame(rng.normal(0,1,(len(card.negative_control_genes),12)),
                  index=card.negative_control_genes, columns=cols)
expr = pd.concat([bg, mk, nc])

res = test_pathway_permutation_null(
    expr, {"glycolysis": card.marker_genes, "neg_control": card.negative_control_genes},
    group_a_cols=core, group_b_cols=rim, n_perm=2000, seed=7)
res = res.set_index("pathway")

# ------------------------------------------------ modality 2: spatial MSI
H = W = 288
yy, xx = np.mgrid[0:H, 0:W]
tissue = ((yy-144)**2 + (xx-144)**2) < 135**2
zone   = ((yy-144)**2 + (xx-144)**2) < 68**2          # the hypoxic core
# Lactate is DEPLETED in the core, not enriched: opposite to H1.
p_ion = np.where(zone, 0.12, 0.55)
lactate = (rng.random((H, W)) < p_ion) & tissue

sp = spatial_block_permutation_test(
    binary_outcome_2d=lactate, binary_zone_2d=zone & tissue,
    eval_mask_2d=tissue, tissue_mask_2d=tissue, n_permutations=2000, seed=7)


print("spatial:", {k: sp[k] for k in sp if not isinstance(sp[k], np.ndarray)})
print()
print(res[[c for c in res.columns if c in
      ("delta_z","perm_p","perm_p_uncorrected","mean_intergene_corr","variance_inflation")]])

# ------------------------------------------------------- score each modality
th = card.gating_thresholds
gly = res.loc["glycolysis"]; ncr = res.loc["neg_control"]

items = [
    EvidenceItem(modality="Transcriptomics", test_name="gene-set permutation (VIF-adjusted)",
        statistic_summary=f"delta_z={gly.delta_z:+.2f}, VIF={gly.variance_inflation:.2f}",
        p_value=float(gly.perm_p_value), fdr_q_value=float(gly.perm_fdr_q),
        effect_size=float(gly.delta_z), direction_matches_h1=bool(gly.delta_z > 0),
        verdict="", warnings=[]),
    EvidenceItem(modality="Spatial MALDI-MSI", test_name="block permutation (auto block)",
        statistic_summary=f"in-zone {sp['obs_rate_in_zone']:.2f} vs out {sp['obs_rate_out_zone']:.2f}",
        p_value=float(sp["p_two_sided"]), fdr_q_value=float(sp["p_two_sided"]),
        effect_size=float(sp["obs_diff"]), direction_matches_h1=bool(sp["obs_diff"] > 0),
        verdict="", warnings=(["underpowered: few blocks"] if sp["underpowered"] else [])),
]
for it in items:
    it.verdict = adjudicate_evidence(it.p_value, it.effect_size, it.direction_matches_h1,
                                     alpha=th["alpha"], min_effect=th["min_effect"])

print("="*72); print("NEGATIVE CONTROL (must not move)")
print(f"  delta_z={ncr.delta_z:+.3f}  p={ncr.perm_p_value:.3f}  -> {'OK' if ncr.perm_p_value>0.05 else 'FAILED'}")
print("="*72); print("PER-MODALITY EVIDENCE")
for it in items:
    print(f"  {it.modality:<20} p={it.p_value:.4f}  effect={it.effect_size:+.2f}  "
          f"matches_H1={it.direction_matches_h1!s:<5} -> {it.verdict}")
    for w in it.warnings: print(f"      warning: {w}")

sc = summarize_scorecard(card, items)
print("="*72); print("OVERALL (patched)"); print(" ", sc.overall_verdict); print(" ", sc.pivot_recommendation)

import importlib.util
V1 = os.environ.get("MOTH_V1_HYPOTHESIS_PY", "")
if not (V1 and os.path.exists(V1)):
    print("\n(Set MOTH_V1_HYPOTHESIS_PY to an unpatched v1.0 hypothesis.py to see the side-by-side.)")
    raise SystemExit
spec = importlib.util.spec_from_file_location("v1", V1)
v1 = importlib.util.module_from_spec(spec); sys.modules["v1"] = v1; spec.loader.exec_module(v1)
v1items = [v1.EvidenceItem(**{**it.__dict__,
    "verdict": v1.adjudicate_evidence(it.p_value, it.effect_size, it.direction_matches_h1,
                                      alpha=th["alpha"], min_effect=th["min_effect"])})
    for it in items]
v1sc = v1.summarize_scorecard(v1.HypothesisCard(**card.__dict__), v1items)
print("="*72); print("OVERALL (v1.0, same data)")
for it in v1items: print(f"  {it.modality:<20} -> {it.verdict}")
print(" ", v1sc.overall_verdict); print(" ", v1sc.pivot_recommendation); print("="*72)
