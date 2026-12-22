"""Direction is decided by the Hypothesis Card, and only by the card.

These tests pin down the change that moved every prediction out of the
analysis scripts and onto the fingerprinted card:

* the one rule that compares an observation with a declared direction;
* that flipping a declared direction flips the verdict, so the verdict really
  is driven by the declaration rather than by anything typed into code;
* that each prediction transcribed from a v1.0 script gives the same answer
  as the comparison it replaced, on the side of the reference the real data
  fall on;
* that reference values are covered by the fingerprint without disturbing the
  digest of any card that declares none;
* the guards added alongside: matrix orientation, and combining slices into
  one spatial test instead of taking the smallest p.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from moth_omics.core.design import _PREDICTIVE_FIELDS, card_fingerprint
from moth_omics.core.hypothesis import (
    direction_against_card,
    get_preset_cards,
    make_blank_card,
    score_against_card,
)
from moth_omics.core.scoring import (
    score_spatial_against_card,
    score_spatial_cohort_against_card,
    score_transcriptomics_against_card,
)


def _card(directions, references=None, **thresholds):
    card = make_blank_card()
    card.predicted_directions = dict(directions)
    card.prediction_references = dict(references or {})
    card.gating_thresholds = dict(thresholds)
    return card


# ---------------------------------------------------------------- the rule ---

@pytest.mark.parametrize("declared,observed,expected", [
    ("up", 1.5, True), ("up", -1.5, False),
    ("down", -1.5, True), ("down", 1.5, False),
    ("UP", 0.3, True),  # case is not meaningful
])
def test_sign_against_zero(declared, observed, expected):
    match, predicted, ref, _ = direction_against_card(_card({"X": declared}), "X", observed)
    assert match is expected and predicted == declared.lower() and ref == 0.0


def test_reference_moves_the_zero_point():
    card = _card({"Glc": "down"}, {"Glc": 5500.0})
    assert direction_against_card(card, "Glc", 4000.0)[0] is True    # below the bar
    assert direction_against_card(card, "Glc", 6000.0)[0] is False   # above the bar
    # Positive, but below the bar: the sign alone would have said "up".
    assert direction_against_card(card, "Glc", 5000.0)[0] is True


@pytest.mark.parametrize("directions,observed,why", [
    ({}, 1.0, "No predicted direction on file"),
    ({"X": "sideways"}, 1.0, "expected 'up' or 'down'"),
    ({"X": "up"}, None, "No observed value"),
    ({"X": "up"}, float("nan"), "No observed value"),
    ({"X": "up"}, 0.0, "equals the reference"),
])
def test_cannot_tell_means_none_and_says_why(directions, observed, why):
    match, _, _, warnings = direction_against_card(_card(directions), "X", observed)
    assert match is None
    assert any(why in w for w in warnings), warnings


def test_none_direction_is_inconclusive_even_when_significant():
    sc = score_against_card(_card({}), "X", p_value=1e-9, observed=5.0)
    assert sc["verdict"] == "Inconclusive"


# ------------------------------------------ the verdict follows the card ---

def test_flipping_the_declared_direction_flips_the_verdict():
    """The demo's kaempferol numbers: p = 0.01161, effect = -1.779.

    Same data, same p, same effect. Only the declaration changes, and the
    verdict changes with it. Nothing typed into code can override this.
    """
    p, effect = 0.01161, -1.779
    assert score_against_card(_card({"Kaempferol": "up"}), "Kaempferol", p, effect)["verdict"] == "Refuted"
    assert score_against_card(_card({"Kaempferol": "down"}), "Kaempferol", p, effect)["verdict"] == "Supported"


def test_moving_the_reference_flips_the_verdict():
    """A significant mean of 5,000: below a 5,500 bar, above a 4,000 bar."""
    hi = _card({"Glc": "down"}, {"Glc": 5500.0})
    lo = _card({"Glc": "down"}, {"Glc": 4000.0})
    assert score_against_card(hi, "Glc", 1e-6, 5000.0, effect_size=-1.0)["verdict"] == "Supported"
    assert score_against_card(lo, "Glc", 1e-6, 5000.0, effect_size=1.0)["verdict"] == "Refuted"


def test_non_significant_is_inconclusive_in_both_directions():
    for d in ("up", "down"):
        assert score_against_card(_card({"X": d}), "X", 0.4, 2.0)["verdict"] == "Inconclusive"


# -------------------------- transcribed predictions behave as v1.0 did ---

PRESETS = get_preset_cards()

# (card, key, v1.0 comparison, observed values on both sides of the reference)
V10_EQUIVALENTS = [
    ("CS2A_LACTUCA_LATICIFERS", "Rubber_CPT_SRPP", lambda x: x > 0, [1.37, -1.51, 0.2, -0.2]),
    ("CS1_PDAC", "Hypoxia_Warburg", lambda x: x > 0, [0.9, -0.4]),
    ("CS1_PDAC", "Islet_Stress_Death", lambda x: x > 0, [0.6, -0.6]),
    ("CS1_PDAC", "TIF_Glucose_vs_Plasma", lambda x: x < 0.0, [-0.93, 0.45, -0.01, 0.01]),
    ("CS1_PDAC", "Islet_Death_Starved_vs_Unstarved", lambda gap: gap > 0, [12.4, -3.1]),
]


@pytest.mark.parametrize("card_id,key,v10,values", V10_EQUIVALENTS)
def test_transcribed_prediction_matches_the_v10_comparison(card_id, key, v10, values):
    card = PRESETS[card_id]
    for x in values:
        assert direction_against_card(card, key, x)[0] is v10(x), (card_id, key, x)


def test_hand_typed_false_items_agree_with_v10_on_the_real_data_side():
    """v1.0 returned False here whatever the data. On the side the published
    data fall on, the card gives the same answer; on the other side it now
    answers differently, which is the point of the change."""
    cs2a, cs2b = PRESETS["CS2A_LACTUCA_LATICIFERS"], PRESETS["CS2B_GUAYULE_DROUGHT"]
    # 2A salt: MVA +1.01, rubber -1.51, contrast +2.52 (from H2's own text).
    assert direction_against_card(cs2a, "Salt_MVA_minus_Rubber", 1.01 - (-1.51))[0] is False
    assert direction_against_card(cs2a, "Salt_MVA_minus_Rubber", -0.5)[0] is True
    # 2B concordance: rho = 0.581 observed. A negative rho is H1's prediction.
    assert direction_against_card(cs2b, "Cross_Cultivar_Drought_Concordance", 0.581)[0] is False
    assert direction_against_card(cs2b, "Cross_Cultivar_Drought_Concordance", -0.4)[0] is True
    # 2B interaction rate against the 5% bar.
    assert direction_against_card(cs2b, "Drought_x_Cultivar_Interaction_Rate", 0.0)[0] is False
    assert direction_against_card(cs2b, "Drought_x_Cultivar_Interaction_Rate", 0.12)[0] is True


def test_2b_interaction_binomial_test_gives_both_verdicts():
    """The binomial test against the bar can refute and can support."""
    card = PRESETS["CS2B_GUAYULE_DROUGHT"]
    bar = card.prediction_references["Drought_x_Cultivar_Interaction_Rate"]
    n = 1927
    for k, expected in ((0, "Refuted"), (int(0.12 * n), "Supported"), (int(0.05 * n), "Inconclusive")):
        p = stats.binomtest(k, n, p=bar, alternative="two-sided").pvalue
        sc = score_against_card(card, "Drought_x_Cultivar_Interaction_Rate", p, k / n, min_effect=0.0)
        assert sc["verdict"] == expected, (k, p, sc)


def test_every_preset_prediction_key_is_valid():
    for card in PRESETS.values():
        for key, d in card.predicted_directions.items():
            assert d in ("up", "down"), (card.id, key, d)
        assert set(card.prediction_references) <= set(card.predicted_directions), card.id


# ----------------------------------------------------------- fingerprint ---

def _v11_digest_without_references(card):
    d = asdict(card)
    payload = {k: d.get(k) for k in _PREDICTIVE_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def test_cards_without_references_keep_their_digest():
    card = PRESETS["CS2A_LACTUCA_LATICIFERS"]
    assert not card.prediction_references
    assert card_fingerprint(card)["digest"] == _v11_digest_without_references(card)
    assert "prediction_references" not in card_fingerprint(card)["fields_hashed"]


def test_changing_a_reference_changes_the_digest():
    card = PRESETS["CS1_PDAC"]
    moved = replace(card, prediction_references={"TIF_Glucose_vs_Plasma": -0.5})
    assert card_fingerprint(card)["digest"] != card_fingerprint(moved)["digest"]
    assert "prediction_references" in card_fingerprint(card)["fields_hashed"]


def test_changing_a_direction_changes_the_digest():
    card = PRESETS["CS2B_GUAYULE_DROUGHT"]
    flipped = replace(card, predicted_directions={
        **card.predicted_directions, "Cross_Cultivar_Drought_Concordance": "up"})
    assert card_fingerprint(card)["digest"] != card_fingerprint(flipped)["digest"]


# ------------------------------------------------- orientation guard ---

def _expr(seed=0, shift=1.5):
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(60)]
    samples = [f"S{i}" for i in range(12)]
    m = pd.DataFrame(rng.normal(0, 1, (60, 12)), index=genes, columns=samples)
    m.loc[["G0", "G1", "G2", "G3"], samples[:6]] += shift
    return m, samples[:6], samples[6:]


def test_transposed_matrix_is_detected_and_scored_the_same():
    m, a, b = _expr()
    card = _card({"Up": "up"})
    card.marker_genes = {"Up": ["G0", "G1", "G2", "G3"]}
    right = score_transcriptomics_against_card(card, m, a, b, n_perm=200, seed=1)
    wrong = score_transcriptomics_against_card(card, m.T, a, b, n_perm=200, seed=1)
    assert [i.verdict for i in right] == [i.verdict for i in wrong]
    assert right[0].p_value == wrong[0].p_value
    assert right[0].verdict == "Supported"
    assert any("transposed" in w for w in wrong[0].warnings)
    assert not any("transposed" in w for w in right[0].warnings)


# ----------------------------------------- spatial: slices, not min p ---

def _slices(*pairs):
    return pd.DataFrame([{"Compartment_Enrichment_Ratio": r, "BlockPerm_p": p} for r, p in pairs])


def test_one_slice_is_scored_exactly_as_before():
    card = _card({"T": "up"})
    df = _slices((3.0, 0.004))
    one = score_spatial_cohort_against_card(card, df, "T")[0]
    ref = score_spatial_against_card(card, df.iloc[0].to_dict(), "T")[0]
    assert (one.verdict, one.p_value, one.effect_size) == (ref.verdict, ref.p_value, ref.effect_size)


def test_slices_are_combined_by_stouffer():
    card = _card({"T": "up"})
    df = _slices((2.0, 0.04), (1.8, 0.06), (2.2, 0.03))
    item = score_spatial_cohort_against_card(card, df, "T")[0]
    zs = [stats.norm.isf(p / 2) for p in (0.04, 0.06, 0.03)]
    expected = 2 * stats.norm.sf(sum(zs) / np.sqrt(3))
    assert item.p_value == pytest.approx(expected)
    assert item.p_value < 0.03          # consistent slices strengthen each other
    assert item.verdict == "Supported"


def test_disagreeing_slices_cancel_instead_of_the_best_one_winning():
    """The old code took min p = 0.001 and would have called this Supported."""
    card = _card({"T": "up"})
    df = _slices((4.0, 0.001), (0.25, 0.001))
    item = score_spatial_cohort_against_card(card, df, "T")[0]
    assert item.verdict == "Inconclusive"
    assert item.p_value > 0.5


# ------------------------------------------------- structural guarantee ---

def test_no_verdict_is_reached_except_through_the_card():
    """The adjudicator is called from one place, score_against_card, which
    reads direction from the card. A direction typed into a module, a case
    study or a generated script is exactly the defect this change removed, so
    any reappearance fails here rather than in review."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sources = [p for p in (root / "moth_omics").rglob("*.py") if p.name != "hypothesis.py"]
    sources += list((root / "scripts").glob("run_case_study_*.py"))
    typed = re.compile(r"direction_matches_h1=(bool\(|True\b|False\b|[A-Za-z_][\w\[\]\"'.]* *[<>]=?)")
    offenders = []
    for path in sources:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if "adjudicate_evidence(" in code or typed.search(code):
                offenders.append(f"{path.relative_to(root)}:{n}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
