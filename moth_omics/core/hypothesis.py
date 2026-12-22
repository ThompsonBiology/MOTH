"""Hypothesis Cards, Evidence Scorecards, and built-in case study presets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from moth_omics.core.chemistry import ONCOLOGY_PDAC_PANEL

VALID_DOMAINS = ("Biomedical", "Plant Biology", "Natural Rubber Bioeconomy", "Custom")
VALID_VERDICTS = ("Supported", "Inconclusive", "Refuted")


@dataclass
class HypothesisCard:
    """Structured biological hypothesis specification for cross-modal testing."""

    id: str
    title: str
    domain: str
    h1_statement: str
    h0_or_h2_statement: str
    null_models: List[str] = field(default_factory=list)
    target_compartments: List[str] = field(default_factory=list)
    condition_groups: List[str] = field(default_factory=list)
    marker_genes: Dict[str, List[str]] = field(default_factory=dict)
    # Direction predicted by H1 for each marker set,
    # keyed by the same names as marker_genes. Values: "up" or "down".
    # Without an entry, a module cannot test direction and must score
    # Inconclusive rather than guessing; see score_marker_set below.
    predicted_directions: Dict[str, str] = field(default_factory=dict)
    # The value a prediction is measured against,
    # keyed like predicted_directions. Absent means 0, so "up" means "positive".
    # Needed when H1 predicts crossing a bar rather than a sign: "glucose below
    # the 5,500 uM plasma level", "interactions in more than 5% of features".
    # Lives on the card, and in the fingerprint, so that the bar cannot be
    # moved after the data are seen without the digest changing.
    prediction_references: Dict[str, float] = field(default_factory=dict)
    negative_control_genes: List[str] = field(default_factory=list)
    # H2's own predictions, same shape as H1's.
    # Supplying these lets MOTH check whether the two hypotheses are
    # distinguishable before it scores either; see core/design.py. Optional:
    # an empty dict disables the check and changes nothing.
    h2_marker_genes: Dict[str, List[str]] = field(default_factory=dict)
    h2_predicted_directions: Dict[str, str] = field(default_factory=dict)
    metabolite_targets: List[Dict[str, Any]] = field(default_factory=list)
    exclusion_markers: List[Dict[str, Any]] = field(default_factory=list)
    gating_thresholds: Dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisCard":
        """Rebuild a card, tolerating fields this version does not know.

        This was `cls(**data)`, which raises on any
        unexpected key. A reproducibility bundle exists to be opened on another
        machine, quite possibly running a different version, so a manifest
        written by a newer release crashed an older install outright instead of
        reading what it could. Unknown keys are now dropped and reported.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            import warnings as _warnings

            _warnings.warn(
                "Hypothesis card contains fields this version of moth-omics does "
                f"not recognise and will ignore: {', '.join(unknown)}. The card was "
                "probably written by a newer release.",
                RuntimeWarning,
                stacklevel=2,
            )
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class EvidenceItem:
    """Statistical verdict from a single analytical test or modality."""

    modality: str
    test_name: str
    statistic_summary: str
    p_value: Optional[float]
    fdr_q_value: Optional[float]
    effect_size: Optional[float]
    direction_matches_h1: Optional[bool]
    verdict: str
    warnings: List[str] = field(default_factory=list)
    # What effect_size is measured in. Without it the
    # number cannot be read: 0.2 is a small Cohen's d but a 15% fold change.
    # One of EFFECT_UNITS, or None for items that carry no effect.
    effect_unit: Optional[str] = None


@dataclass
class EvidenceScorecard:
    """Aggregated cross-modal hypothesis scorecard."""

    hypothesis_id: str
    items: List[EvidenceItem]
    overall_verdict: str
    pivot_recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "items": [asdict(item) for item in self.items],
            "overall_verdict": self.overall_verdict,
            "pivot_recommendation": self.pivot_recommendation,
        }


def adjudicate_evidence(
    p_value: Optional[float],
    effect_size: Optional[float],
    direction_matches_h1: Optional[bool],
    alpha: float = 0.05,
    min_effect: float = 0.2,
) -> str:
    """Classify a single modality test as Supported, Inconclusive, or Refuted.

    The rule is symmetric: identical statistical evidence is required to support
    or to refute H1, and only the direction of the effect decides which verdict
    applies. A non-significant result is Inconclusive regardless of direction,
    because absence of evidence is not evidence of absence. Claiming that a
    hypothesis is refuted requires a significant effect pointing away from the
    prediction; to argue instead that no meaningful effect exists, use an
    equivalence test, which needs adequate power.

    Parameters
    ----------
    alpha
        Two-sided significance threshold applied in both directions.
    min_effect
        Minimum |effect size| for a significant result to count either way.
        Set to 0.0 to disable the effect-size gate.
    """
    if p_value is None or direction_matches_h1 is None:
        return "Inconclusive"

    significant = p_value < alpha
    large_enough = effect_size is None or abs(effect_size) >= min_effect

    if significant and large_enough:
        return "Supported" if direction_matches_h1 else "Refuted"

    return "Inconclusive"


def _benjamini_hochberg(p_values: List[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), capped at 1."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def adjust_scorecard_for_multiplicity(
    card: HypothesisCard, items: List[EvidenceItem]
) -> List[EvidenceItem]:
    """Correct every verdict for the number of tests of H1 on the scorecard.

    Each item's verdict is first decided on its own
    test's p-value. A scorecard runs many such tests against one hypothesis, so
    some would cross alpha by chance. This applies Benjamini-Hochberg across
    exactly those tests and re-reads each verdict against the corrected value.

    The family is every item that can carry a verdict: it has a p-value and a
    direction to compare. Context items, and sets the card makes no prediction
    for, cannot be Supported or Refuted, so they are not part of it. Module-level
    q-values are not reused, because each is corrected over a different family
    (every gene set tested, every feature in a metabolomics table), which is the
    wrong one for a target named in advance.

    Correction can only lower significance, so it can only move a verdict to
    Inconclusive, never the other way. The item's fdr_q_value becomes the
    corrected value the verdict now rests on, and a downgrade says so in its
    warnings. Rows outside the family have their fdr_q_value cleared. Calling
    this twice gives the same result as calling it once.
    """
    thresholds = card.gating_thresholds or {}
    alpha = float(thresholds.get("alpha", thresholds.get("fdr_alpha", 0.05)))
    family = [
        i for i, it in enumerate(items)
        if it.p_value is not None and np.isfinite(float(it.p_value))
        and it.direction_matches_h1 is not None
    ]
    # Rows outside the family carry no verdict, so no q-value either: the
    # column holds only values a verdict rests on. Without this, a context row
    # kept whatever its module or script had put there, which could be its raw
    # p-value shown as if it were corrected.
    in_family = set(family)
    out = [it if i in in_family or it.fdr_q_value is None else replace(it, fdr_q_value=None)
           for i, it in enumerate(items)]
    if not family:
        return out
    q_values = _benjamini_hochberg([float(items[i].p_value) for i in family])
    m = len(family)
    for i, qv in zip(family, q_values):
        it = items[i]
        verdict, warnings = it.verdict, list(it.warnings)
        if verdict in ("Supported", "Refuted") and qv >= alpha:
            warnings.append(
                f"{verdict} at p = {float(it.p_value):.3g}, but not after correcting for "
                f"the {m} tests of H1 on this scorecard (Benjamini-Hochberg q = {qv:.3g}); "
                "downgraded to Inconclusive."
            )
            verdict = "Inconclusive"
        out[i] = replace(it, fdr_q_value=float(qv), verdict=verdict, warnings=warnings)
    return out


def summarize_scorecard(card: HypothesisCard, items: List[EvidenceItem]) -> EvidenceScorecard:
    """Correct for multiplicity, combine modality verdicts, flag conflicts.

    The returned scorecard's items are the corrected ones. Display and export
    those, not the list passed in.
    """
    items = adjust_scorecard_for_multiplicity(card, list(items))
    if not items:
        return EvidenceScorecard(
            hypothesis_id=card.id,
            items=[],
            overall_verdict="Inconclusive",
            pivot_recommendation="Run at least one module to populate evidence.",
        )

    verdicts = {item.verdict for item in items}

    if "Refuted" in verdicts and "Supported" in verdicts:
        overall = "Inconclusive"
        pivot = (
            "Conflicting evidence across modalities: at least one test supports H1 "
            "and at least one refutes it. Neither verdict carries on its own; "
            "reconcile the modalities before concluding. Alternative on file: "
            f"{card.h0_or_h2_statement}"
        )
    elif "Refuted" in verdicts:
        # The cross-modal discordance branch that stood here in v1.0 is
        # unreachable now: any scorecard with both a Supported and a Refuted
        # modality is caught by the conflict branch above, so reaching this
        # point means nothing supported H1.
        overall = "Refuted"
        pivot = (
            f"Evidence refutes H1. This does not by itself support any alternative; "
            f"score H2 on its own pre-stated predictions: "
            f"{card.h0_or_h2_statement}"
        )
    elif all(v == "Supported" for v in verdicts):
        overall = "Supported"
        pivot = "All executed modalities consistently support H1 under tested parameters."
    elif "Supported" in verdicts:
        overall = "Inconclusive"
        pivot = (
            "Partial support for H1; inspect inconclusive modalities, sample size, "
            "or confounding factors before finalizing conclusions."
        )
    else:
        overall = "Inconclusive"
        pivot = "No modality reached decisive significance for or against H1."

    return EvidenceScorecard(
        hypothesis_id=card.id,
        items=items,
        overall_verdict=overall,
        pivot_recommendation=pivot,
    )


def save_card_json(card: HypothesisCard, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")


def load_card_json(path: str | Path) -> HypothesisCard:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return HypothesisCard.from_dict(raw)


def card_to_yaml(card: HypothesisCard) -> str:
    return yaml.safe_dump(card.to_dict(), sort_keys=False)


def get_preset_cards() -> Dict[str, HypothesisCard]:
    """Return built-in Hypothesis Cards for Case Study 1 (PDAC) and Case Study 2 (Asteraceae 2A & 2B)."""
    cs1 = HypothesisCard(
        id="CS1_PDAC",
        title="PDAC Type 3c Diabetes: Localized Glucose Starvation vs. Randle-Cycle Lipotoxicity & Hypoxia",
        domain="Biomedical",
        h1_statement=(
            "H1 (Localized Glucose Starvation): Neoadjuvant-surviving epithelial cells "
            "upregulate PDK4/SLC16A3 to consume local glucose, creating spatial glucose voids "
            "where adjacent pancreatic islets undergo ULK1/TXNIP/ATG5/BAX/CASP3 failure."
        ),
        h0_or_h2_statement=(
            "H2 (Randle-Cycle Lipotoxicity & Purine Hypoxia): Free fatty acids and acylcarnitines "
            "(CD36/FABP4/PDK4 switch alongside SLC2A1 suppression) and tissue hypoxia drive beta-cell "
            "ER stress (HSPA5) and islet injury without requiring localized spatial glucose depletion voids."
        ),
        null_models=[
            "H0a (Losartan Vascular Collapse): PECAM1/VWF loss causes uniform ischemia.",
            "H0b (Nivolumab Autoimmune Attack): Checkpoint/cytotoxic T-cell spike in islets.",
            "H0c (MALDI Matrix/Vascular Artifact): <500 Da dopamine cluster or heme suppression drives false voids.",
        ],
        target_compartments=["Epithelial", "Endocrine", "Endothelial", "Immune", "Human Plasma"],
        condition_groups=["Untreated", "Treated", "CRTln", "PDAC vs Control vs Chronic Pancreatitis"],
        marker_genes={
            "Hypoxia_Warburg": ["PDK1", "PDK3", "SLC16A3", "SLC2A1", "LDHA", "HIF1A", "VEGFA"],
            "Randle_Lipid_Switch": ["CD36", "FABP4", "CPT1A", "PPARA", "PLIN2", "ACSL4"],
            "Islet_Stress_Death": [
                "ULK1",
                "SIRT1",
                "TXNIP",
                "ATG5",
                "BAX",
                "CASP3",
                "CASP9",
                "DDIT3",
                "ATF4",
                "HSPA5",
                "BAK1",
                "PPP1R15A",
                "DNAJB9",
                "PDIA4",
                "SOD2",
            ],
            "Null_Control_Vascular_Immune": ["PECAM1", "VWF", "FAS", "CD274", "CXCL10"],
        },
        # v1.0 finalized H1 directional predictions (DLT confirmed):
        # - Hypoxia_Warburg excludes housekeeping PDK2 (kept in negative_control_genes)
        #   and excludes PDK4 because PDK4 rises under both glucose starvation (H1) and
        #   fatty-acid/PPAR switching (H2) and therefore cannot discriminate H1 from H2.
        # - Randle_Lipid_Switch belongs to H2 (not scored against H1).
        # - Null_Control_Vascular_Immune is an H0 control set (no direction).
        # - TIF_Glucose_vs_Plasma uses reference 0.0 (log2 fold-change vs measured
        #   matched murine plasma in Sullivan et al., 2019 fig2-data1).
        predicted_directions={
            "Hypoxia_Warburg": "up",
            "Islet_Stress_Death": "up",
            "TIF_Glucose_vs_Plasma": "down",
            "Islet_Death_Starved_vs_Unstarved": "up",
        },
        prediction_references={"TIF_Glucose_vs_Plasma": 0.0},
        negative_control_genes=["PECAM1", "VWF", "FAS", "CD274", "CXCL10", "PDK2"],
        metabolite_targets=[m for m in ONCOLOGY_PDAC_PANEL if m["name"] != "Heme b"],
        exclusion_markers=[m for m in ONCOLOGY_PDAC_PANEL if m["name"] == "Heme b"],
        gating_thresholds={
            "tol_da": 0.1,
            "glc_gate": 0.25,
            "lac_gate": 0.50,
            "sm_power": 1.5,
            "sm_thresh": 0.30,
            "halo_dilations": 25.0,
            "heme_pct": 80.0,
            "zombie_power": 1.5,
            "zombie_thresh": 0.40,
            "dead_power": 3.0,
            "dead_thresh": 0.30,
        },
        notes=(
            "Datasets: GSE202051, Werba et al. (2023), Sullivan et al. (2019) fig2-data1 matched TIF vs Plasma, "
            "ST004767 (N=210 human plasma, frozen snapshot), Wu et al. (2025) T2-T11. "
            "Note: PDK4 motivated initial investigation of H1, but is excluded from the H1-vs-H2 discriminating "
            "Hypoxia_Warburg set because it is induced by both fasting (H1) and fatty-acid/PPAR activation (H2)."
        ),
    )

    cs2a = HypothesisCard(
        id="CS2A_LACTUCA_LATICIFERS",
        title="Dandelion-Type Articulated Laticifers (Lactuca sativa): Stress-Induced Rubber vs. Metabolic Forking",
        domain="Plant Biology",
        h1_statement=(
            "H1 (Abiotic Stress Rubber Induction): Cold (0h-7d) and drought/heat/salt (0h-48h) "
            "broadly co-induce mevalonate/MEP precursors and cis-prenyltransferase/SRPP latex rubber "
            "synthesis across dandelion-tribe articulated laticifers (GSE241604, N=53)."
        ),
        h0_or_h2_statement=(
            "H2 (Stress-Specific Bidirectional Gating & Metabolic Uncoupling): Rubber CPT/SRPP flips "
            "bidirectionally between drought induction (+1.37) and salt repression (-1.51) while "
            "upstream MVA precursors surge under salt (+1.01), cold diverts sucrose to inulin/fructans (+1.74), "
            "and competitive permutation nulls separate specific pathways from sample-level Welch inflation (e.g., sesquiterpene lactones)."
        ),
        null_models=[
            "H0 (Random Background Co-Variation): Curated KEGG/EC/PFAM pathways do not exceed 1,000 size-matched random gene-set permutations.",
        ],
        target_compartments=["Articulated Laticifers", "Whole Leaf"],
        condition_groups=["Cold 7d vs 0h", "Drought 48h vs 0h", "Heat 48h vs 0h", "Salt 48h vs 0h"],
        marker_genes={
            "Rubber_CPT_SRPP": ["Lsat_1_v5_gn_2_73420.1", "Lsat_1_v5_gn_8_147461.1", "Lsat_1_v5_gn_8_147700.3"],
            "Sesquiterpene_Lactone": ["Lsat_1_v5_gn_1_121241.1", "Lsat_1_v5_gn_3_65300.1", "Lsat_1_v5_gn_7_33101.1"],
            "Inulin_Fructan": ["Lsat_1_v5_gn_9_59600.1", "Lsat_1_v5_gn_3_23940.1"],
        },
        # v1.0 finalized H1 predictions (DLT confirmed):
        # - Rubber_CPT_SRPP ("up") and Salt_MVA_minus_Rubber ("down") test H1 directly.
        # - Inulin_Fructan is an H2 competing cold-storage sink (not scored against H1).
        # - Sesquiterpene_Lactone is an exploratory / statistical-control set (no H1 direction).
        predicted_directions={
            "Rubber_CPT_SRPP": "up",
            "Salt_MVA_minus_Rubber": "down",
        },
        negative_control_genes=["Lsat_1_v5_gn_2_124860.1"],
        metabolite_targets=[
            {"name": "Sesquiterpene lactones / Costunolide", "polarity": "pos", "role": "Competing FPP branch product"},
            {"name": "Inulin / Fructan oligosaccharides", "polarity": "neg", "role": "Competing sucrose sink"},
        ],
        exclusion_markers=[],
        gating_thresholds={"min_cpm": 1.0, "n_perm": 1000, "fdr_alpha": 0.05},
        notes="Datasets: NCBI GEO GSE241604 (Cold PI284/UC N=23 + Drought/Heat/Salt N=30; 23,933 genes) annotated via PLAZA Dicots 5.0.",
    )

    cs2b = HypothesisCard(
        id="CS2B_GUAYULE_DROUGHT",
        title="Guayule Bark Parenchyma (Parthenium argentatum): Cultivar-Divergent Rewiring vs. Constitutive Architecture Under Drought",
        domain="Natural Rubber Bioeconomy",
        h1_statement=(
            "H1 (Cultivar-Divergent Drought Rewiring): Drought drives statistically widespread "
            "genotype-specific metabolic interactions (Drought x Cultivar, FDR < 0.05) across "
            "guayule cultivars AZ-4 and CAL-2 in MS2-verified LC-MS features."
        ),
        h0_or_h2_statement=(
            "H2 (Constitutive Genotype Dominance + Conserved Drought Core): Basal cultivar architecture "
            "dominates variance over drought while MS2 xenobiotic filtering (H0) removes mis-annotated "
            "synthetic drugs/plasticizers and confines cultivar-by-drought interactions to a narrow "
            "subset of specialized secondary nodes rather than widespread metabolome rewiring."
        ),
        null_models=[
            "H0 (Putative Drug/Xenobiotic Annotation Artifact): Synthetic pharmaceuticals and plasticizers distort pathway enrichment without MS2/ppm filtering.",
        ],
        target_compartments=["Intracellular Bark Parenchyma", "Leaf & Stem Extract"],
        condition_groups=["DR_AZ4", "DR_CAL2", "IR_AZ4", "IR_CAL2"],
        marker_genes={},
        # v1.0 finalized predictions (DLT confirmed):
        # - Nelson et al. (2019) BLAST2GO keyword terms moved to notes since CS3 H1 is
        #   a metabolomics interaction prevalence claim, not a gene-set expression test.
        predicted_directions={
            "Drought_x_Cultivar_Interaction_Rate": "up",
            "Cross_Cultivar_Drought_Concordance": "down",
        },
        prediction_references={
            "Drought_x_Cultivar_Interaction_Rate": 0.05,
            "Cross_Cultivar_Drought_Concordance": 0.0,
        },
        negative_control_genes=[],
        metabolite_targets=[
            {"name": "Triterpenoids / Saponins", "polarity": "pos/neg", "role": "Competing terpene resin sink"},
            {"name": "Flavonoids / Phenolics", "polarity": "pos/neg", "role": "Stress phenylpropanoid sink"},
            {"name": "Osmolytes / Lysophospholipids", "polarity": "pos/neg", "role": "Drought membrane & osmotic adjustment"},
        ],
        exclusion_markers=[],
        gating_thresholds={"mzcloud_min": 70.0, "frag_min": 50.0, "max_ppm": 5.0, "fdr_alpha": 0.05},
        notes=(
            "Datasets: Phan & Abdel-Haleem (2026) MOESM3 2x2 factorial LC-MS (1,927 features x 12 samples) "
            "+ Nelson et al. (2019) field drought DEGs (n=644; BLAST2GO reproduction keywords: "
            "terpene synthase, squalene epoxidase, sterol, sucrose, proline)."
        ),
    )

    return {card.id: card for card in (cs1, cs2a, cs2b)}


def make_blank_card() -> HypothesisCard:
    """Create an empty customizable HypothesisCard template for user-defined multi-omic studies."""
    return HypothesisCard(
        id="CUSTOM_STUDY",
        title="Custom Multi-Omic Investigation",
        domain="General Biology",
        h1_statement="H1: Specific transcriptional, spatial, and/or metabolic axes shift significantly between conditions.",
        h0_or_h2_statement="H0: Observed differences reflect null noise, vascular/matrix artifacts, or database mismatches.",
        null_models=[
            "H0a: Technical batch, ionization suppression, or library-size artifact",
            "H0b: Unverified annotation (>5 ppm, missing MS2/RI, or non-native xenobiotic)",
        ],
        target_compartments=["Target Compartment", "Reference Compartment"],
        condition_groups=["Control", "Treated"],
        marker_genes={"Primary_Axis": []},
        negative_control_genes=[],
        metabolite_targets=[],
        exclusion_markers=[],
        gating_thresholds={"fdr_alpha": 0.05, "max_ppm": 5.0, "mzcloud_min": 70.0},
        notes="User-defined blank hypothesis template.",
    )


# ---------------------------------------------------------------------------
#
# Scoring a marker set against the card's stated prediction.
#
# Before this, the app derived `direction_matches_h1` from `sig_n > 0`: the
# direction was taken to match whenever anything reached significance. That is
# not a direction test, and combined with an unsigned effect size
# (`cohens_d.abs().max()`) and a p-value taken as the smallest q across every
# feature, it returned "Supported" for essentially any dataset, including one
# where every gene moved opposite to the prediction.
#
# The functions below score a marker set the way the card implies it should be:
#   * the set-level statistic comes from the permutation null, not from the
#     single best feature;
#   * the effect keeps its sign;
#   * direction is compared against a prediction the card actually states;
#   * when the card states no prediction, the result is Inconclusive with a
#     warning, never a guess.
# ---------------------------------------------------------------------------

def check_negative_controls(
    control_result: Optional[Dict[str, Any]],
    alpha: float = 0.05,
) -> List[str]:
    """Warn when the card's negative controls move.

    `negative_control_genes` is declared on every preset card and was not read
    anywhere in the codebase. Controls that move alongside the markers indicate
    a batch, normalisation or library-size effect rather than the predicted
    biology, and a verdict that ignores them is not safeguarded at all.
    """
    if not control_result:
        return ["No negative-control result supplied; verdict is unguarded."]
    p = control_result.get("p_value")
    if p is None:
        return ["Negative controls were not tested."]
    if p < alpha:
        return [
            f"Negative controls moved (p={p:.4g} < {alpha}). A systematic effect "
            "is present; treat any supported verdict as unsafe until resolved."
        ]
    return []


# Effect-size gates by unit.
#
# A single min_effect of 0.2 used to be applied to every modality, though the
# numbers it was compared with were on different scales: Cohen's d for some
# modules, delta_z or a log2 ratio for others. The gate now looks up a threshold
# for the unit the effect is actually in. Where Cohen (1988) gives a convention
# for "small", that is the default, so every gate means the same thing: at
# least a small effect on its own scale. A card overrides any of them with
# gating_thresholds["min_effect_<unit>"]. The legacy key "min_effect" is the
# Cohen's d threshold, which is how the design-stage power check already read it.
EFFECT_UNITS: Dict[str, Tuple[float, str]] = {
    "cohens_d": (0.2, "Cohen's d, standardized mean difference; 0.2 is Cohen's 'small'"),
    "cohens_h": (0.2, "Cohen's h, difference of arcsine-transformed proportions; 0.2 is 'small'"),
    "cohens_q": (0.1, "Cohen's q, difference of Fisher-z correlations; 0.1 is 'small'"),
    "log2_ratio": (float(np.log2(1.2)), "log2 fold change or enrichment ratio; no Cohen convention "
                   "exists, so the default is 1.2-fold, the enrichment bar v1.0 used"),
    "unspecified": (0.2, "unit not recorded; 0.2 applied with no scale behind it"),
}


def min_effect_for(card: "HypothesisCard", unit: Optional[str]) -> Tuple[float, List[str]]:
    """Threshold for an effect in ``unit``: the card's value, else the default."""
    unit = unit or "unspecified"
    thresholds = card.gating_thresholds or {}
    warnings: List[str] = []
    if unit not in EFFECT_UNITS:
        warnings.append(f"Unknown effect unit {unit!r}; treated as unspecified.")
        unit = "unspecified"
    key = f"min_effect_{unit}"
    if key in thresholds:
        return float(thresholds[key]), warnings
    if unit == "cohens_d" and ("min_effect" in thresholds or "min_abs_effect" in thresholds):
        return float(thresholds.get("min_effect", thresholds.get("min_abs_effect"))), warnings
    if unit == "unspecified":
        warnings.append(
            "Effect size has no recorded unit, so the size gate (0.2) has no "
            "defined meaning for it."
        )
    return EFFECT_UNITS[unit][0], warnings


def direction_against_card(
    card: "HypothesisCard",
    key: str,
    observed: Optional[float],
) -> Tuple[Optional[bool], Optional[str], float, List[str]]:
    """Compare an observed value against the direction the card declares.

    The single place in MOTH that decides whether a
    result went the way H1 said it would. Every module and case study calls
    this, so the rule cannot drift between them, and the prediction it reads is
    the one on the card, which is fingerprinted, rather than a comparison typed
    into a script.

    The card declares ``predicted_directions[key]`` as "up" or "down", and
    optionally ``prediction_references[key]`` as the value that "up" and "down"
    are measured from (default 0). The result is:

    * True   observed lies on the declared side of the reference
    * False  observed lies on the other side
    * None   no prediction on file, an unreadable one, no observation, or an
             observation exactly at the reference, which has no direction

    None is deliberate. A module that cannot tell which way H1 points must not
    guess, and adjudicate_evidence scores None as Inconclusive.

    Returns (matches, predicted, reference, warnings).
    """
    warnings: List[str] = []
    predicted = (card.predicted_directions or {}).get(key)
    reference = float((getattr(card, "prediction_references", None) or {}).get(key, 0.0))

    if predicted is None:
        warnings.append(
            f"No predicted direction on file for '{key}'. Add one to the "
            "Hypothesis Card to make this testable; scored Inconclusive because "
            "direction cannot be evaluated."
        )
        return None, None, reference, warnings
    if str(predicted).lower() not in {"up", "down"}:
        warnings.append(
            f"Predicted direction for '{key}' is {predicted!r}; expected 'up' or "
            "'down'. Scored Inconclusive."
        )
        return None, str(predicted), reference, warnings
    if observed is None or not np.isfinite(float(observed)):
        warnings.append(f"No observed value available for '{key}'.")
        return None, str(predicted).lower(), reference, warnings

    diff = float(observed) - reference
    if diff == 0.0:
        warnings.append(
            f"Observed value for '{key}' equals the reference ({reference:g}) "
            "exactly, so it has no direction."
        )
        return None, str(predicted).lower(), reference, warnings
    return (diff > 0) == (str(predicted).lower() == "up"), str(predicted).lower(), reference, warnings


def score_against_card(
    card: "HypothesisCard",
    key: str,
    p_value: Optional[float],
    observed: Optional[float],
    effect_size: Optional[float] = None,
    control_result: Optional[Dict[str, Any]] = None,
    min_effect: Optional[float] = None,
    effect_unit: str = "unspecified",
) -> Dict[str, Any]:
    """Score one result against the card: significance, size, and direction.

    Parameters
    ----------
    key
        Name of the prediction on the card (a marker set, a metabolite, or a
        named contrast such as ``"TIF_Glucose_vs_Plasma"``).
    p_value
        The p-value of the test that produced ``observed``. One test, not the
        smallest p across many.
    observed
        The value whose side of the reference decides direction, e.g. a signed
        delta_z, a log2 fold change, or a mean concentration.
    effect_size
        The quantity the min_effect gate is applied to. Defaults to
        ``observed - reference``, the signed distance from the bar.
    effect_unit
        What ``effect_size`` is measured in, one of EFFECT_UNITS. Decides which
        size threshold applies, so effects on different scales are not held to
        one number.
    min_effect
        Overrides the unit's threshold. Rarely needed; passed explicitly so the
        override is visible.

    Returns a dict with ``verdict``, ``direction_matches_h1``, ``effect_size``,
    ``p_value``, ``predicted_direction``, ``reference`` and ``warnings``.
    """
    thresholds = card.gating_thresholds or {}
    # Cards in this repo use "fdr_alpha"; "alpha" is accepted as a synonym so a
    # card written either way is scored at the threshold it declares rather than
    # silently falling back to the default.
    alpha = float(thresholds.get("alpha", thresholds.get("fdr_alpha", 0.05)))
    direction_matches, predicted, reference, warnings = direction_against_card(card, key, observed)
    if min_effect is None:
        min_effect, unit_warnings = min_effect_for(card, effect_unit)
        warnings.extend(unit_warnings)
    if effect_size is None and observed is not None and np.isfinite(float(observed)):
        effect_size = float(observed) - reference

    warnings.extend(check_negative_controls(control_result, alpha=alpha))

    verdict = adjudicate_evidence(
        p_value=p_value,
        effect_size=effect_size,
        direction_matches_h1=direction_matches,
        alpha=alpha,
        min_effect=float(min_effect),
    )

    # A supported verdict with failing controls is not support.
    if verdict == "Supported" and any("Negative controls moved" in w for w in warnings):
        verdict = "Inconclusive"
        warnings.append("Verdict downgraded to Inconclusive: negative controls failed.")

    return {
        "verdict": verdict,
        "direction_matches_h1": direction_matches,
        "effect_size": effect_size,
        "p_value": p_value,
        "predicted_direction": predicted,
        "reference": reference,
        "effect_unit": effect_unit,
        "min_effect": float(min_effect),
        "warnings": warnings,
    }


def score_marker_set(
    card: "HypothesisCard",
    set_name: str,
    p_value: Optional[float],
    signed_effect: Optional[float],
    control_result: Optional[Dict[str, Any]] = None,
    effect_unit: str = "unspecified",
) -> Dict[str, Any]:
    """Score one marker set against the direction the card predicts for it.

    Kept for the modules that already call it. It is score_against_card with
    the set's signed effect as both the observation and the effect size.

    Parameters
    ----------
    p_value
        Set-level p-value, e.g. `perm_p_value` from
        `test_pathway_permutation_null`. Not the minimum q across all features.
    signed_effect
        Set-level effect with its sign preserved, e.g. `delta_z`. A positive
        value means the set moved up in group A relative to group B.
    """
    return score_against_card(
        card, set_name, p_value, observed=signed_effect,
        effect_size=signed_effect, control_result=control_result,
        effect_unit=effect_unit,
    )
