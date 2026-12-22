"""Design checks that run before, or alongside, scoring.

Four capabilities, each optional and each inert unless the Hypothesis Card
supplies the fields it needs.

1. `check_discriminability` asks whether H1 and H2 are distinguishable at all.
   A marker predicted by both hypotheses in the same direction cannot move you
   between them however it behaves, so a verdict resting on such markers is
   decoration. This generalises a concrete problem in Case Study 1: H1 reads
   PDK4 as glucose starvation and H2 reads the same gene as lipid switching,
   and PDK4 is induced by both fasting and fatty acids, so measuring it settles
   nothing.

2. `equivalence_test` performs TOST, two one-sided tests, so that "no
   meaningful effect" can be asserted rather than merely failed to reject.
   Without it a tool premised on the difference between absence of evidence and
   evidence of absence can only ever report one side of it.

3. `power_for_design` estimates, before any data is examined, whether the study
   could detect the effect it predicts. A design that cannot is worth knowing
   about at card-writing time, not after.

4. `card_fingerprint` produces a stable hash of the predictive content of a
   card, so the card can be deposited somewhere outside the author's control
   and the export can later prove which card the analysis was run against.
   MOTH records what was declared; this is what lets a reader check when.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

__all__ = [
    "check_discriminability",
    "equivalence_test",
    "power_for_design",
    "card_fingerprint",
    "verify_card_fingerprint",
    "design_report",
]


# --------------------------------------------------------------------------
# 1. Can these two hypotheses be told apart?
# --------------------------------------------------------------------------

def check_discriminability(card) -> Dict[str, Any]:
    """Report which markers can and cannot distinguish H1 from H2.

    A marker is *non-discriminating* when both hypotheses claim it and predict
    the same direction: whatever it does is consistent with both, so it carries
    no information about which is true. A marker claimed by both but in
    opposite directions is the most informative kind there is, and is reported
    separately as a decisive marker.

    Returns a dict with `discriminating`, `non_discriminating`, `decisive`,
    `h1_only`, `h2_only`, `fraction_discriminating` and `warnings`. When the
    card supplies no H2 markers the check is skipped and says so, rather than
    guessing.
    """
    h1 = {k: set(v) for k, v in (card.marker_genes or {}).items()}
    h2 = {k: set(v) for k, v in (getattr(card, "h2_marker_genes", None) or {}).items()}
    d1 = {k: str(v).lower() for k, v in (card.predicted_directions or {}).items()}
    d2 = {k: str(v).lower() for k, v in (getattr(card, "h2_predicted_directions", None) or {}).items()}

    if not h2:
        return {
            "checked": False,
            "warnings": [
                "H2 declares no marker genes, so discriminability cannot be "
                "checked. Add h2_marker_genes and h2_predicted_directions to "
                "the card to find out whether the design can tell H1 from H2."
            ],
            "discriminating": [], "non_discriminating": [], "decisive": [],
            "h1_only": sorted(set().union(*h1.values())) if h1 else [],
            "h2_only": [], "fraction_discriminating": None,
        }

    h1_genes = set().union(*h1.values()) if h1 else set()
    h2_genes = set().union(*h2.values()) if h2 else set()

    def direction_of(gene, sets, dirs):
        for name, members in sets.items():
            if gene in members:
                return dirs.get(name)
        return None

    shared = sorted(h1_genes & h2_genes)
    non_disc, decisive, ambiguous = [], [], []
    for g in shared:
        a, b = direction_of(g, h1, d1), direction_of(g, h2, d2)
        if a is None or b is None:
            ambiguous.append(g)
        elif a == b:
            non_disc.append(g)
        else:
            decisive.append(g)

    discriminating = sorted((h1_genes - h2_genes) | set(decisive))
    total = len(h1_genes) or 1
    frac = len(discriminating & h1_genes if isinstance(discriminating, set)
               else set(discriminating) & h1_genes) / total

    warnings: List[str] = []
    if non_disc:
        warnings.append(
            f"{len(non_disc)} marker(s) are predicted by both H1 and H2 in the "
            f"same direction and cannot distinguish them: {', '.join(non_disc[:8])}"
            + (" ..." if len(non_disc) > 8 else "")
            + ". A verdict resting on these is not evidence for either hypothesis."
        )
    if ambiguous:
        warnings.append(
            f"{len(ambiguous)} marker(s) appear in both hypotheses but at least one "
            "lacks a predicted direction, so discriminability is unknown for them."
        )
    if frac < 0.5:
        warnings.append(
            f"Only {frac:.0%} of H1's markers can discriminate it from H2. This "
            "design is weak for telling the two hypotheses apart regardless of "
            "how the statistics come out."
        )
    if decisive:
        warnings.append(
            f"{len(decisive)} marker(s) are predicted in OPPOSITE directions by H1 "
            f"and H2 and are therefore decisive: {', '.join(decisive[:8])}"
            + (" ..." if len(decisive) > 8 else "") + ". Prioritise these."
        )

    return {
        "checked": True,
        "discriminating": discriminating,
        "non_discriminating": non_disc,
        "decisive": decisive,
        "ambiguous": ambiguous,
        "h1_only": sorted(h1_genes - h2_genes),
        "h2_only": sorted(h2_genes - h1_genes),
        "fraction_discriminating": float(frac),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# 2. Asserting a null, rather than failing to reject one
# --------------------------------------------------------------------------

def equivalence_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    bound: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Two one-sided tests (TOST) for equivalence within +/- `bound`.

    `bound` is the smallest effect considered meaningful, in the same units as
    the data. Equivalence is concluded when BOTH one-sided tests reject, i.e.
    the confidence interval for the difference lies entirely inside the bounds.

    A non-significant ordinary t-test says only that a difference was not
    detected. This says the difference is small enough not to matter, which is
    a positive finding and requires adequate power to earn.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"verdict": "Inconclusive", "reason": "too few observations",
                "p_tost": None, "ci": None}

    diff = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    if se == 0:
        return {"verdict": "Inconclusive", "reason": "zero variance",
                "p_tost": None, "ci": None}

    df = (se**4) / (
        (a.var(ddof=1) / len(a))**2 / (len(a) - 1)
        + (b.var(ddof=1) / len(b))**2 / (len(b) - 1)
    )
    t_lower = (diff + bound) / se
    t_upper = (diff - bound) / se
    p_lower = float(stats.t.sf(t_lower, df))     # H0: diff <= -bound
    p_upper = float(stats.t.cdf(t_upper, df))    # H0: diff >= +bound
    p_tost = max(p_lower, p_upper)

    crit = float(stats.t.ppf(1 - alpha, df))
    ci = (diff - crit * se, diff + crit * se)       # the (1 - 2*alpha) interval
    equivalent = p_tost < alpha

    # The counterpart to TOST: is the difference
    # demonstrably LARGER than the bound? That holds when the same interval lies
    # entirely beyond +bound or entirely below -bound. This function used to
    # return only Equivalent or Inconclusive, so a large, clearly significant
    # difference (the demo's glycolysis: -2.0, interval -2.35 to -1.65 against a
    # 0.5 bound) was reported as Inconclusive. Equivalent and Different cannot
    # both hold, because the interval cannot sit inside and outside the bounds.
    p_beyond_upper = float(stats.t.sf((diff - bound) / se, df))   # H0: diff <= +bound
    p_beyond_lower = float(stats.t.cdf((diff + bound) / se, df))  # H0: diff >= -bound
    p_meaningful = min(p_beyond_upper, p_beyond_lower)
    different = p_meaningful < alpha

    _, p_diff = stats.ttest_ind(a, b, equal_var=False)
    if equivalent:
        verdict = "Equivalent"
        note = ("Equivalent: the difference is bounded within the stated smallest "
                "effect of interest. This is a positive finding, not a failure to reject.")
    elif different:
        verdict = "Different"
        note = ("Different: the whole interval lies beyond the stated smallest effect "
                "of interest, so the difference is not only detected but larger than "
                "what you declared negligible.")
    else:
        verdict = "Inconclusive"
        if float(p_diff) < alpha:
            note = ("A difference is detected, but the interval reaches inside the bound, "
                    "so it cannot be shown to exceed what you declared negligible.")
        else:
            note = ("Not equivalent and not different: the data cannot place the "
                    "difference inside the bounds, nor show one outside them. Usually "
                    "means insufficient power.")
    return {
        "verdict": verdict,
        "p_tost": p_tost,
        "p_meaningful_difference": p_meaningful,
        "p_difference": float(p_diff),
        "difference": diff,
        "ci": ci,
        "ci_level": 1.0 - 2.0 * alpha,
        "bound": float(bound),
        "df": float(df),
        "note": note,
    }


# --------------------------------------------------------------------------
# 3. Could this design detect what it predicts?
# --------------------------------------------------------------------------

def power_for_design(
    n_per_group: int,
    effect_size: float,
    alpha: float = 0.05,
    n_groups: int = 2,
    n_tests: int = 1,
) -> Dict[str, Any]:
    """Power for a two-sample comparison, with multiplicity accounted for.

    `effect_size` is Cohen's d. `n_tests` applies a Bonferroni-style correction
    to alpha, which is conservative relative to Benjamini-Hochberg but gives
    the right order of magnitude and the right warning.

    This is meant to be run when the card is written, not after. A design that
    cannot detect its own predicted effect is worth discovering then.
    """
    if n_per_group < 2:
        return {"power": 0.0, "warnings": ["Fewer than 2 samples per group."]}

    alpha_eff = alpha / max(int(n_tests), 1)
    df = n_groups * (n_per_group - 1)
    ncp = abs(effect_size) * np.sqrt(n_per_group / 2.0)
    crit = stats.t.ppf(1 - alpha_eff / 2, df)
    power = float(
        stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    )

    warnings: List[str] = []
    if power < 0.5:
        warnings.append(
            f"Power is {power:.0%} to detect d = {effect_size:.2f} at n = "
            f"{n_per_group} per group with {n_tests} test(s). A non-significant "
            "result from this design is uninformative: it cannot distinguish a "
            "real effect from no effect."
        )
    elif power < 0.8:
        warnings.append(
            f"Power is {power:.0%}, below the conventional 80%. Interpret a "
            "null result with care."
        )

    n_needed = None
    for n in range(2, 5001):
        d_f = n_groups * (n - 1)
        c = stats.t.ppf(1 - alpha_eff / 2, d_f)
        nc = abs(effect_size) * np.sqrt(n / 2.0)
        if stats.nct.sf(c, d_f, nc) + stats.nct.cdf(-c, d_f, nc) >= 0.8:
            n_needed = n
            break

    return {
        "power": power,
        "alpha_effective": float(alpha_eff),
        "n_per_group": int(n_per_group),
        "effect_size": float(effect_size),
        "n_tests": int(n_tests),
        "n_per_group_for_80pct": n_needed,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# 4. Proving which card the analysis was run against
# --------------------------------------------------------------------------

_PREDICTIVE_FIELDS = (
    "h1_statement", "h0_or_h2_statement", "null_models", "target_compartments",
    "condition_groups", "marker_genes", "predicted_directions",
    "negative_control_genes", "metabolite_targets", "exclusion_markers",
    "gating_thresholds", "h2_marker_genes", "h2_predicted_directions",
)


def card_fingerprint(card) -> Dict[str, str]:
    """A stable SHA-256 over the card's predictive content.

    Only the fields that constitute a prediction are hashed; the title, id,
    domain and free-text notes are excluded so that editorial changes do not
    invalidate a deposited fingerprint while a changed prediction does.

    Deposit the returned digest somewhere outside your own control before
    looking at the data: an OSF registration, a public repository commit, or an
    OpenTimestamps proof. The export can then carry the digest, and a reader
    can confirm the analysis was run against the card that was deposited.
    """
    d = asdict(card)
    payload = {k: d.get(k) for k in _PREDICTIVE_FIELDS}
    # A reference value is part of the prediction
    # ("below 5,500 uM" is a different claim from "below 4,000 uM"), so it is
    # hashed. It is added only when present, so every card that declares none
    # keeps exactly the digest it had before this field existed: a digest
    # already deposited stays valid.
    if d.get("prediction_references"):
        payload["prediction_references"] = d["prediction_references"]
    fields_hashed = list(_PREDICTIVE_FIELDS) + (
        ["prediction_references"] if d.get("prediction_references") else []
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "algorithm": "sha256",
        "digest": digest,
        "fields_hashed": fields_hashed,
        "note": (
            "Deposit this digest before examining the data. MOTH records what "
            "was declared; a timestamped deposit is what establishes when."
        ),
    }


def verify_card_fingerprint(card, expected_digest: str) -> Dict[str, Any]:
    """Check a card against a previously deposited digest."""
    actual = card_fingerprint(card)["digest"]
    ok = actual == expected_digest
    return {
        "matches": ok,
        "expected": expected_digest,
        "actual": actual,
        "warnings": [] if ok else [
            "The card does not match the deposited fingerprint. Its predictive "
            "content changed after deposit, so results from it are not "
            "pre-registered under that deposit."
        ],
    }


# --------------------------------------------------------------------------

def design_report(
    card,
    n_per_group: Optional[int] = None,
    n_tests: int = 1,
) -> Dict[str, Any]:
    """Run every applicable design check and collect the warnings.

    Intended to be run when the card is finished and before any data is
    examined. Checks that the card lacks the fields for are skipped and say so.
    """
    thresholds = card.gating_thresholds or {}
    alpha = float(thresholds.get("alpha", thresholds.get("fdr_alpha", 0.05)))
    min_effect = float(thresholds.get("min_effect_cohens_d", thresholds.get("min_effect",
                                      thresholds.get("min_abs_effect", 0.2))))

    disc = check_discriminability(card)
    fp = card_fingerprint(card)
    pw = (power_for_design(n_per_group, min_effect, alpha=alpha, n_tests=n_tests)
          if n_per_group else
          {"power": None, "warnings": ["No sample size supplied; power not computed."]})

    return {
        "fingerprint": fp,
        "discriminability": disc,
        "power": pw,
        "warnings": list(disc.get("warnings", [])) + list(pw.get("warnings", [])),
    }
