"""Verdicts are corrected for multiplicity, and effect sizes are held to a bar
for their own unit.

Two defects an external review found in the release:

1. Verdicts rested on each test's raw p-value. A scorecard runs several tests
   of one hypothesis, so some cross alpha by chance. The q-values that were
   shown came from each module's own family (every gene set, every feature in a
   table), not from the scorecard's tests of H1.
2. One effect-size gate, 0.2, was applied to numbers on different scales.

These tests pin the repair: Benjamini-Hochberg across the scorecard's tests of
H1, applied once in summarize_scorecard, able only to downgrade; and a
threshold looked up by the unit each effect is in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from moth_omics.core.hypothesis import (
    EFFECT_UNITS,
    EvidenceItem,
    _benjamini_hochberg,
    adjust_scorecard_for_multiplicity,
    make_blank_card,
    min_effect_for,
    score_against_card,
    summarize_scorecard,
)
from moth_omics.core.scoring import context_item, differential_results_by_name
from moth_omics.core.transcriptomics import test_pathway_permutation_null as pathway_perm_null


def _card(**thresholds):
    c = make_blank_card()
    c.gating_thresholds = dict(thresholds)
    return c


def _item(p, verdict, direction=True, name="t", effect=1.0):
    return EvidenceItem(modality="m", test_name=name, statistic_summary="", p_value=p,
                        fdr_q_value=None, effect_size=effect, direction_matches_h1=direction,
                        verdict=verdict, effect_unit="cohens_d")


# ------------------------------------------------------ multiplicity ---

def test_bh_matches_scipy():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.uniform(0, 1, rng.integers(1, 30)) ** 3
        assert np.allclose(_benjamini_hochberg(list(p)), stats.false_discovery_control(p, method="bh"))


def test_a_verdict_that_does_not_survive_correction_is_downgraded():
    card = _card()
    items = [_item(0.03, "Supported", name="a"), _item(0.9, "Inconclusive", name="b")]
    out = adjust_scorecard_for_multiplicity(card, items)
    assert out[0].fdr_q_value == pytest.approx(0.06)
    assert out[0].verdict == "Inconclusive"
    assert any("downgraded to Inconclusive" in w for w in out[0].warnings)


def test_a_verdict_that_survives_is_kept():
    out = adjust_scorecard_for_multiplicity(_card(), [_item(0.002, "Refuted", direction=False),
                                                     _item(0.5, "Inconclusive")])
    assert out[0].verdict == "Refuted" and out[0].fdr_q_value == pytest.approx(0.004)


def test_correction_never_upgrades():
    """Inconclusive for any reason stays Inconclusive: q is never below p."""
    items = [_item(0.001, "Inconclusive", effect=0.05),   # failed the size gate
             _item(0.0001, "Inconclusive")]               # e.g. negative controls moved
    assert [i.verdict for i in adjust_scorecard_for_multiplicity(_card(), items)] == ["Inconclusive"] * 2


def test_family_is_only_items_that_can_carry_a_verdict():
    """Context items and sets with no predicted direction cannot be Supported or
    Refuted, so adding them must not change anyone else's q-value."""
    base = [_item(0.01, "Supported", name="a"), _item(0.04, "Supported", name="b")]
    noise = [context_item("x", "s", "n"), _item(0.9, "Inconclusive", direction=None, name="c")]
    q_base = [i.fdr_q_value for i in adjust_scorecard_for_multiplicity(_card(), base)]
    q_mixed = [i.fdr_q_value for i in adjust_scorecard_for_multiplicity(_card(), base + noise)][:2]
    assert q_base == q_mixed
    out = adjust_scorecard_for_multiplicity(_card(), base + noise)
    assert out[2].fdr_q_value is None and out[3].fdr_q_value is None


def test_rows_without_a_verdict_carry_no_q_value():
    """Case study 2B's field-RNA context row arrived with its raw p in the q
    column. A q shown beside a verdict must be the corrected one, and a row
    with no verdict has none."""
    ctx = _item(2.4e-08, "Inconclusive", direction=None, name="ctx")
    ctx.fdr_q_value = 2.4e-08
    out = adjust_scorecard_for_multiplicity(_card(), [_item(0.01, "Supported"), ctx])
    assert out[1].fdr_q_value is None and ctx.fdr_q_value == 2.4e-08


def test_inputs_are_not_mutated_and_correction_is_idempotent():
    items = [_item(0.03, "Supported", name="a"), _item(0.9, "Inconclusive", name="b")]
    once = summarize_scorecard(_card(), items).items
    twice = summarize_scorecard(_card(), once).items
    assert items[0].verdict == "Supported" and items[0].fdr_q_value is None
    assert [(i.verdict, i.fdr_q_value, len(i.warnings)) for i in once] == \
           [(i.verdict, i.fdr_q_value, len(i.warnings)) for i in twice]


def test_overall_verdict_uses_the_corrected_items():
    items = [_item(0.04, "Refuted", direction=False, name="a"),
             _item(0.6, "Inconclusive", name="b"), _item(0.8, "Inconclusive", name="c")]
    sc = summarize_scorecard(_card(), items)
    assert sc.overall_verdict == "Inconclusive"           # was "Refuted" on the raw p
    assert sc.items[0].verdict == "Inconclusive"


def test_card_alpha_is_used():
    items = [_item(0.03, "Supported", name="a"), _item(0.9, "Inconclusive", name="b")]
    out = adjust_scorecard_for_multiplicity(_card(fdr_alpha=0.10), items)
    assert out[0].verdict == "Supported"                   # q = 0.06 < 0.10


# ------------------------------------------------------------- units ---

def test_defaults_are_cohens_small_where_a_convention_exists():
    assert EFFECT_UNITS["cohens_d"][0] == 0.2
    assert EFFECT_UNITS["cohens_h"][0] == 0.2
    assert EFFECT_UNITS["cohens_q"][0] == 0.1
    assert EFFECT_UNITS["log2_ratio"][0] == pytest.approx(np.log2(1.2))


def test_the_same_number_passes_on_one_scale_and_fails_on_another():
    card = _card()
    card.predicted_directions = {"X": "up"}
    as_q = score_against_card(card, "X", 1e-6, 0.15, effect_unit="cohens_q")
    as_d = score_against_card(card, "X", 1e-6, 0.15, effect_unit="cohens_d")
    assert as_q["verdict"] == "Supported" and as_d["verdict"] == "Inconclusive"


def test_card_overrides_one_unit_without_touching_the_others():
    card = _card(min_effect_log2_ratio=1.0)
    assert min_effect_for(card, "log2_ratio")[0] == 1.0
    assert min_effect_for(card, "cohens_d")[0] == 0.2


def test_legacy_min_effect_is_the_cohens_d_threshold_only():
    card = _card(min_effect=0.5)
    assert min_effect_for(card, "cohens_d")[0] == 0.5
    assert min_effect_for(card, "log2_ratio")[0] == pytest.approx(np.log2(1.2))
    assert min_effect_for(card, "cohens_q")[0] == 0.1


@pytest.mark.parametrize("unit,why", [("unspecified", "no recorded unit"), ("furlongs", "Unknown effect unit")])
def test_unknown_or_missing_units_say_so(unit, why):
    _, warnings = min_effect_for(_card(), unit)
    assert any(why in w for w in warnings)


def test_metabolite_effect_unit_follows_the_column_it_came_from():
    df = pd.DataFrame({"feature": ["A", "B", "C"], "welch_p_value": [0.01] * 3,
                       "cohens_d": [1.0, np.nan, np.nan], "log2fc": [np.nan, 0.8, np.nan],
                       "effect_size": [np.nan, np.nan, 0.3]})
    out = differential_results_by_name(df, ["A", "B", "C", "missing"])
    assert out["A"]["effect_unit"] == "cohens_d"
    assert out["B"]["effect_unit"] == "log2_ratio"
    assert out["C"]["effect_unit"] == "unspecified"
    assert out["missing"] == {}


def test_set_cohens_d_is_the_set_scores_standardized_difference():
    rng = np.random.default_rng(5)
    genes, samples = [f"G{i}" for i in range(40)], [f"S{i}" for i in range(10)]
    m = pd.DataFrame(rng.normal(0, 1, (40, 10)), index=genes, columns=samples)
    m.loc[["G0", "G1", "G2"], samples[:5]] += 1.0
    row = pathway_perm_null(m, {"P": ["G0", "G1", "G2"]}, samples[:5], samples[5:],
                                        n_perm=50, seed=1).iloc[0]
    sub = m[samples]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1, ddof=1), axis=0)
    score = z.loc[["G0", "G1", "G2"]].mean(axis=0).values
    a, b = score[:5], score[5:]
    pooled = np.sqrt((4 * a.var(ddof=1) + 4 * b.var(ddof=1)) / 8)
    assert row["set_cohens_d"] == pytest.approx((a.mean() - b.mean()) / pooled)
    assert np.sign(row["set_cohens_d"]) == np.sign(row["delta_z"])


def test_cohens_h_and_q_as_used_in_case_study_2b():
    # Interaction rate 0 against a 5% bar: h = -2 asin(sqrt(0.05)), about -0.45.
    h = 2 * np.arcsin(0.0) - 2 * np.arcsin(np.sqrt(0.05))
    assert h == pytest.approx(-0.4510, abs=1e-4) and abs(h) >= EFFECT_UNITS["cohens_h"][0]
    # Concordance rho = 0.581 against reference 0: q = atanh(0.581), about 0.66.
    assert np.arctanh(0.581) == pytest.approx(0.6640, abs=1e-4)


# ---------------------------------------------- what the user sees ---

def test_app_shows_corrected_items_with_units():
    """The table in the app must be the corrected one. Before this change the
    scorecard's overall verdict was computed but the raw items were displayed."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parents[1] / "moth_omics" / "app.py")
    at = AppTest.from_file(app, default_timeout=120)
    at.run()
    next(b for b in at.button if b.key == "btn_load_demo").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    ev = next(d.value for d in at.dataframe
              if isinstance(d.value, pd.DataFrame) and "verdict" in d.value.columns)

    bearing = ev[ev["p_value"].notna() & ev["direction_matches_h1"].notna()]
    expected_q = _benjamini_hochberg(list(bearing["p_value"].astype(float)))
    assert np.allclose(bearing["fdr_q_value"].astype(float), expected_q)
    decided = bearing[bearing["verdict"].isin(["Supported", "Refuted"])]
    assert (decided["fdr_q_value"].astype(float) < 0.05).all()
    assert bearing["effect_unit"].notna().all()
