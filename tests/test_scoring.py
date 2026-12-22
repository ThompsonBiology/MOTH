"""Tests for card-driven scoring (moth_omics.core.scoring)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from moth_omics.core.hypothesis import HypothesisCard
from moth_omics.core.scoring import (
    context_item,
    score_metabolite_targets_against_card,
    score_spatial_against_card,
    score_transcriptomics_against_card,
)

MARKERS = [f"M{i}" for i in range(12)]
CONTROLS = [f"C{i}" for i in range(8)]
BACKGROUND = [f"B{i}" for i in range(200)]
COLS = [f"a{i}" for i in range(6)] + [f"b{i}" for i in range(6)]
GROUP_A, GROUP_B = COLS[:6], COLS[6:]


def _expr(marker_shift: float, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def block(index, shift=0.0, corr=0.0):
        shared = rng.normal(0, corr, len(COLS))
        df = pd.DataFrame(
            [shared + rng.normal(0, 1, len(COLS)) for _ in index],
            index=index, columns=COLS,
        )
        df[GROUP_A] += shift
        return df

    return pd.concat([
        block(BACKGROUND),
        block(MARKERS, shift=marker_shift, corr=0.7),
        block(CONTROLS),
    ])


def _card(**kw) -> HypothesisCard:
    base = dict(
        id="t", title="t", domain="d",
        h1_statement="markers rise", h0_or_h2_statement="H2",
        marker_genes={"markers": MARKERS},
        predicted_directions={"markers": "up"},
        negative_control_genes=CONTROLS,
        gating_thresholds={"alpha": 0.05, "min_effect": 0.2},
    )
    base.update(kw)
    return HypothesisCard(**base)


def _marker_item(items):
    return next(i for i in items if "markers" in i.test_name)


def test_marker_set_scored_on_declared_genes_not_whole_transcriptome() -> None:
    items = score_transcriptomics_against_card(
        _card(), _expr(+1.8), GROUP_A, GROUP_B, n_perm=400,
        whole_set_summary="200 DEGs",
    )
    marker = _marker_item(items)
    assert marker.verdict == "Supported"
    assert marker.effect_size > 0
    assert "12/12 genes" in marker.statistic_summary

    ctx = next(i for i in items if "[context]" in i.modality)
    assert ctx.p_value is None and ctx.effect_size is None
    assert ctx.verdict == "Inconclusive"


def test_opposite_direction_refutes_rather_than_supports() -> None:
    """The defect this replaces returned Supported for either direction."""
    up = _marker_item(score_transcriptomics_against_card(
        _card(), _expr(+1.8), GROUP_A, GROUP_B, n_perm=400))
    down = _marker_item(score_transcriptomics_against_card(
        _card(), _expr(-1.8), GROUP_A, GROUP_B, n_perm=400))

    # The sign is kept and the direction is evaluated against the card, which is
    # the part the old `sig_n > 0` flag could not do.
    assert up.effect_size > 0 > down.effect_size
    assert up.direction_matches_h1 is True
    assert down.direction_matches_h1 is False

    # Whatever else happens, a set moving against the prediction must never be
    # reported as supporting it. That was the defect.
    assert up.verdict == "Supported"
    assert down.verdict in {"Refuted", "Inconclusive"}
    assert down.verdict != "Supported"


def test_module_with_no_declarations_declines_to_score() -> None:
    items = score_transcriptomics_against_card(
        _card(marker_genes={}), _expr(+1.8), GROUP_A, GROUP_B, n_perm=200)
    assert len(items) == 1
    assert items[0].verdict == "Inconclusive"
    assert any("declares no marker genes" in w for w in items[0].warnings)


def test_missing_genes_are_reported_not_silently_skipped() -> None:
    card = _card(marker_genes={"markers": ["NOT_PRESENT_1", "NOT_PRESENT_2"]})
    item = _marker_item(score_transcriptomics_against_card(
        card, _expr(+1.8), GROUP_A, GROUP_B, n_perm=200))
    assert item.verdict == "Inconclusive"
    assert item.p_value is None
    assert any("Too few genes" in w for w in item.warnings)


def test_fdr_alpha_is_honoured_as_a_synonym_for_alpha() -> None:
    """Every card in this repo declares fdr_alpha, not alpha."""
    strict = _card(gating_thresholds={"fdr_alpha": 1e-6, "min_effect": 0.2})
    item = _marker_item(score_transcriptomics_against_card(
        strict, _expr(+1.8), GROUP_A, GROUP_B, n_perm=400))
    assert item.verdict == "Inconclusive"


def test_spatial_depletion_is_negative_and_refutes_an_enrichment_prediction() -> None:
    card = _card(marker_genes={}, predicted_directions={"lactate": "up"})
    enriched = score_spatial_against_card(
        card, {"Compartment_Enrichment_Ratio": 4.0, "BlockPerm_p": 0.001}, "lactate")[0]
    depleted = score_spatial_against_card(
        card, {"Compartment_Enrichment_Ratio": 0.25, "BlockPerm_p": 0.001}, "lactate")[0]
    assert enriched.verdict == "Supported" and enriched.effect_size > 0
    assert depleted.verdict == "Refuted" and depleted.effect_size < 0


def test_spatial_underpowered_flag_reaches_the_warnings() -> None:
    card = _card(marker_genes={}, predicted_directions={"lactate": "up"})
    item = score_spatial_against_card(card, {
        "Compartment_Enrichment_Ratio": 4.0, "BlockPerm_p": 0.001,
        "BlockPerm_Underpowered": True, "BlockPerm_NBlocks": 8,
        "BlockPerm_BlockSize": 42,
    }, "lactate")[0]
    assert any("underpowered" in w.lower() for w in item.warnings)


def test_metabolite_target_direction_is_tested() -> None:
    card = _card(
        marker_genes={},
        metabolite_targets=[{"name": "lactate", "mz": 89.0244}],
        predicted_directions={"lactate": "up"},
    )
    up = score_metabolite_targets_against_card(
        card, {"lactate": {"p_value": 0.01, "effect_size": +1.1}})[0]
    down = score_metabolite_targets_against_card(
        card, {"lactate": {"p_value": 0.01, "effect_size": -1.1}})[0]
    assert up.verdict == "Supported"
    assert down.verdict == "Refuted"


def test_context_item_cannot_swing_a_scorecard() -> None:
    item = context_item("Any", "1000 features significant", "context only")
    assert item.p_value is None
    assert item.direction_matches_h1 is None
    assert item.verdict == "Inconclusive"


# ---------------------------------------------------------------------------
# differential_results_by_name
#
# The whole point of this helper is that it does NOT drop the sign and does NOT
# conflate "measured and flat" with "never measured". Both were defects in the
# code it replaces, so both get a test.
# ---------------------------------------------------------------------------

def test_differential_results_preserves_the_sign_of_the_effect():
    from moth_omics.core.scoring import differential_results_by_name
    df = pd.DataFrame(
        {"welch_p_value": [0.01, 0.02], "fdr_q_value": [0.03, 0.04], "cohens_d": [-1.2, 0.9]},
        index=["Down_Target", "Up_Target"],
    )
    out = differential_results_by_name(df, ["Down_Target", "Up_Target"])
    assert out["Down_Target"]["effect_size"] == pytest.approx(-1.2)
    assert out["Up_Target"]["effect_size"] == pytest.approx(0.9)


def test_absent_target_is_distinguished_from_a_flat_one():
    """A target never measured must not read as a target measured and null."""
    from moth_omics.core.scoring import differential_results_by_name
    df = pd.DataFrame(
        {"welch_p_value": [0.9], "fdr_q_value": [0.95], "cohens_d": [0.0]},
        index=["Measured_But_Flat"],
    )
    out = differential_results_by_name(df, ["Measured_But_Flat", "Never_Measured"])
    assert out["Measured_But_Flat"]["effect_size"] == pytest.approx(0.0)
    assert out["Measured_But_Flat"]["p_value"] == pytest.approx(0.9)
    assert out["Never_Measured"] == {}, "an unmeasured target must map to an empty dict"


@pytest.mark.parametrize(
    "name_col", ["feature", "compound", "compound_name", "metabolite", "name"]
)
def test_name_is_found_in_any_of_the_accepted_label_columns(name_col):
    """The tabular loader accepts several vendor layouts; so must this."""
    from moth_omics.core.scoring import differential_results_by_name
    df = pd.DataFrame({
        name_col: ["Proline"],
        "welch_p_value": [0.004], "fdr_q_value": [0.02], "cohens_d": [1.4],
    })
    out = differential_results_by_name(df, ["Proline"])
    assert out["Proline"]["effect_size"] == pytest.approx(1.4)


def test_log2fc_is_accepted_when_cohens_d_is_absent():
    from moth_omics.core.scoring import differential_results_by_name
    df = pd.DataFrame({"pvalue": [0.01], "padj": [0.04], "log2fc": [-2.5]}, index=["X"])
    out = differential_results_by_name(df, ["X"])
    assert out["X"]["effect_size"] == pytest.approx(-2.5)
    assert out["X"]["fdr_q_value"] == pytest.approx(0.04)


def test_empty_table_returns_nothing_rather_than_raising():
    from moth_omics.core.scoring import differential_results_by_name
    assert differential_results_by_name(pd.DataFrame(), ["A"]) == {}
    assert differential_results_by_name(None, ["A"]) == {}
