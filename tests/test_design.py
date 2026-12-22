"""Tests for design-stage checks (moth_omics.core.design)."""

from __future__ import annotations

import numpy as np
import pytest

from moth_omics.core.hypothesis import HypothesisCard
from moth_omics.core.design import (
    card_fingerprint,
    check_discriminability,
    design_report,
    equivalence_test,
    power_for_design,
    verify_card_fingerprint,
)


def _card(**kw):
    base = dict(
        id="t", title="t", domain="d",
        h1_statement="H1", h0_or_h2_statement="H2",
        marker_genes={"a": ["SHARED", "ONLY_H1"]},
        predicted_directions={"a": "up"},
        gating_thresholds={"fdr_alpha": 0.05, "min_effect": 0.2},
    )
    base.update(kw)
    return HypothesisCard(**base)


# --- 1. discriminability ---------------------------------------------------

def test_marker_claimed_by_both_in_same_direction_is_flagged() -> None:
    """The PDK4 problem: a gene both hypotheses predict settles nothing."""
    card = _card(
        h2_marker_genes={"b": ["SHARED", "ONLY_H2"]},
        h2_predicted_directions={"b": "up"},
    )
    res = check_discriminability(card)
    assert res["non_discriminating"] == ["SHARED"]
    assert "ONLY_H1" in res["discriminating"]
    assert any("cannot distinguish" in w for w in res["warnings"])


def test_opposite_predictions_make_a_marker_decisive() -> None:
    card = _card(
        h2_marker_genes={"b": ["SHARED"]},
        h2_predicted_directions={"b": "down"},
    )
    res = check_discriminability(card)
    assert res["decisive"] == ["SHARED"]
    assert res["non_discriminating"] == []
    assert any("decisive" in w for w in res["warnings"])


def test_check_is_skipped_not_guessed_when_h2_is_undeclared() -> None:
    res = check_discriminability(_card())
    assert res["checked"] is False
    assert any("cannot be checked" in w for w in res["warnings"])


# --- 2. equivalence --------------------------------------------------------

def test_tost_asserts_equivalence_where_a_t_test_only_fails_to_reject() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 120), rng.normal(0.02, 1, 120)
    res = equivalence_test(a, b, bound=0.5)
    assert res["verdict"] == "Equivalent"
    assert res["p_tost"] < 0.05
    assert res["p_difference"] > 0.05      # ordinary test says only "not detected"


def test_tost_declines_to_assert_equivalence_when_underpowered() -> None:
    rng = np.random.default_rng(1)
    res = equivalence_test(rng.normal(0, 1, 5), rng.normal(0, 1, 5), bound=0.5)
    assert res["verdict"] == "Inconclusive"


def test_tost_calls_a_large_real_difference_different() -> None:
    """This test used to assert "Inconclusive"
    for a 2 SD difference with 100 per group, which recorded the defect: the
    function could not return Different at all."""
    rng = np.random.default_rng(2)
    res = equivalence_test(rng.normal(0, 1, 100), rng.normal(2.0, 1, 100), bound=0.5)
    assert res["verdict"] == "Different"
    assert res["p_difference"] < 0.001
    assert res["ci"][1] < -0.5


def test_tost_detected_but_not_beyond_the_bound_is_inconclusive() -> None:
    """Significant against zero, but the interval reaches inside the bound."""
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 1, 400), rng.normal(0.5, 1, 400)
    res = equivalence_test(a, b, bound=0.5)
    assert res["p_difference"] < 0.05
    assert res["ci"][0] < -0.5 < res["ci"][1]
    assert res["verdict"] == "Inconclusive"
    assert "cannot be shown to exceed" in res["note"]


def test_tost_interval_is_the_1_minus_2alpha_interval() -> None:
    rng = np.random.default_rng(5)
    res = equivalence_test(rng.normal(0, 1, 30), rng.normal(0, 1, 30), bound=0.5, alpha=0.05)
    assert res["ci_level"] == pytest.approx(0.90)


def test_tost_verdicts_never_overlap() -> None:
    rng = np.random.default_rng(6)
    for shift in np.linspace(-2, 2, 41):
        res = equivalence_test(rng.normal(0, 1, 50), rng.normal(shift, 1, 50), bound=0.5)
        lo, hi = res["ci"]
        if res["verdict"] == "Equivalent":
            assert -0.5 < lo and hi < 0.5
        if res["verdict"] == "Different":
            assert lo > 0.5 or hi < -0.5


# --- 3. power --------------------------------------------------------------

def test_small_designs_are_flagged_as_uninformative() -> None:
    res = power_for_design(n_per_group=6, effect_size=0.2)
    assert res["power"] < 0.2
    assert any("uninformative" in w for w in res["warnings"])


def test_power_rises_with_n_and_multiplicity_lowers_it() -> None:
    small = power_for_design(n_per_group=6, effect_size=0.8)
    large = power_for_design(n_per_group=60, effect_size=0.8)
    many = power_for_design(n_per_group=60, effect_size=0.8, n_tests=40)
    assert large["power"] > small["power"]
    assert many["power"] < large["power"]


def test_required_sample_size_is_reported() -> None:
    res = power_for_design(n_per_group=6, effect_size=0.5)
    assert res["n_per_group_for_80pct"] > 6


# --- 4. fingerprint --------------------------------------------------------

def test_editorial_changes_do_not_invalidate_a_deposit() -> None:
    card = _card()
    before = card_fingerprint(card)["digest"]
    card.title = "a different title"
    card.notes = "some notes"
    assert card_fingerprint(card)["digest"] == before


def test_changing_a_prediction_breaks_the_fingerprint() -> None:
    card = _card()
    before = card_fingerprint(card)["digest"]
    card.predicted_directions = {"a": "down"}
    res = verify_card_fingerprint(card, before)
    assert res["matches"] is False
    assert any("changed after deposit" in w for w in res["warnings"])


def test_fingerprint_is_stable_across_dict_ordering() -> None:
    a = _card(marker_genes={"x": ["G1", "G2"], "y": ["G3"]})
    b = _card(marker_genes={"y": ["G3"], "x": ["G1", "G2"]})
    assert card_fingerprint(a)["digest"] == card_fingerprint(b)["digest"]


# --- report ----------------------------------------------------------------

def test_design_report_collects_every_applicable_warning() -> None:
    card = _card(
        h2_marker_genes={"b": ["SHARED"]},
        h2_predicted_directions={"b": "up"},
    )
    rep = design_report(card, n_per_group=6, n_tests=40)
    assert rep["fingerprint"]["digest"]
    assert rep["discriminability"]["checked"] is True
    assert rep["power"]["power"] < 0.2
    assert len(rep["warnings"]) >= 2
