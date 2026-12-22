"""Null-calibration tests.

The rest of the suite checks that each method detects an effect when one exists.
These check the opposite and equally important property: that a method does *not*
report significance when nothing is going on. A test can pass every existing
sensitivity check while still flagging a third of pure noise as significant, which
is how both permutation tests in this package came to be mis-calibrated.

Replicate counts are kept modest so the suite stays quick; thresholds are set
loosely enough to tolerate Monte Carlo noise but tight enough to fail if the
calibration regresses to its earlier behaviour (36% and 55% false positives).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from moth_omics.core.hypothesis import adjudicate_evidence
from moth_omics.core.spatial_msi import (
    auto_block_size,
    estimate_correlation_range,
    spatial_block_permutation_test,
)
from moth_omics.core.transcriptomics import test_pathway_permutation_null

ALPHA = 0.05
MAX_FALSE_POSITIVE_RATE = 0.15  # nominal 5%; allows Monte Carlo slack, fails on regression


def _smooth_binary(rng: np.random.Generator, size: int, sigma: float, frac: float) -> np.ndarray:
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), sigma)
    return field > np.quantile(field, 1.0 - frac)


@pytest.mark.parametrize("sigma,size", [(2.0, 96), (8.0, 160)])
def test_spatial_block_permutation_null_calibration(sigma: float, size: int) -> None:
    """Unrelated but spatially smooth maps must not come out associated.

    The smoother case uses a larger image so that enough independent blocks remain;
    the small-image regime is covered by test_few_blocks_are_flagged_underpowered.
    """
    rng = np.random.default_rng(1)
    reps = 60
    mask = np.ones((size, size), dtype=bool)
    hits = 0
    for i in range(reps):
        outcome = _smooth_binary(rng, size, sigma, 0.3)
        zone = _smooth_binary(rng, size, sigma, 0.3)  # independent of outcome
        res = spatial_block_permutation_test(
            outcome, zone, mask, block_size=None, n_permutations=199, seed=i
        )
        hits += res["p_two_sided"] < ALPHA
    rate = hits / reps
    assert rate <= MAX_FALSE_POSITIVE_RATE, (
        f"false-positive rate {rate:.1%} at smoothing sigma={sigma} "
        f"(expected about {ALPHA:.0%})"
    )


def test_few_blocks_are_flagged_underpowered() -> None:
    """A very smooth zone on a small image leaves too few blocks to trust."""
    rng = np.random.default_rng(2)
    size = 96
    mask = np.ones((size, size), dtype=bool)
    res = spatial_block_permutation_test(
        _smooth_binary(rng, size, 10.0, 0.3),
        _smooth_binary(rng, size, 10.0, 0.3),
        mask,
        block_size=None,
        n_permutations=199,
        seed=0,
    )
    assert res["n_blocks"] < 16
    assert res["underpowered"] is True


def test_block_size_grows_with_smoothness() -> None:
    """The chosen block must track the autocorrelation range, not a fixed constant."""
    rng = np.random.default_rng(7)
    mask = np.ones((96, 96), dtype=bool)
    rough = auto_block_size(_smooth_binary(rng, 96, 1.0, 0.3), mask)
    smooth = auto_block_size(_smooth_binary(rng, 96, 10.0, 0.3), mask)
    assert smooth > rough, f"block size did not grow with smoothness ({rough} -> {smooth})"
    assert estimate_correlation_range(_smooth_binary(rng, 96, 10.0, 0.3), mask) >= 2


@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_pathway_permutation_null_calibration(rho: float) -> None:
    """Co-regulated gene sets with no group difference must not come out significant."""
    rng = np.random.default_rng(7)
    n_genes, n_a, n_b, k, reps = 2000, 3, 3, 30, 60
    cols = [f"s{i}" for i in range(n_a + n_b)]
    hits = 0
    for r in range(reps):
        X = rng.standard_normal((n_genes, n_a + n_b))
        shared = rng.standard_normal(n_a + n_b)
        X[:k] = np.sqrt(1 - rho) * X[:k] + np.sqrt(rho) * shared  # co-regulation, no group effect
        df = pd.DataFrame(X, index=[f"g{i}" for i in range(n_genes)], columns=cols)
        res = test_pathway_permutation_null(
            df, {"PW": df.index[:k]}, cols[:n_a], cols[n_a:], n_perm=300, seed=r
        )
        hits += res["perm_p_value"].iloc[0] < ALPHA
    rate = hits / reps
    assert rate <= MAX_FALSE_POSITIVE_RATE, (
        f"false-positive rate {rate:.1%} at inter-gene correlation {rho} "
        f"(expected about {ALPHA:.0%})"
    )


def test_pathway_permutation_retains_power() -> None:
    """Calibration must not come at the cost of missing a real effect."""
    rng = np.random.default_rng(3)
    n_genes, n_a, n_b, k, reps = 2000, 3, 3, 30, 30
    cols = [f"s{i}" for i in range(n_a + n_b)]
    hits = 0
    for r in range(reps):
        X = rng.standard_normal((n_genes, n_a + n_b))
        shared = rng.standard_normal(n_a + n_b)
        X[:k] = np.sqrt(0.9) * X[:k] + np.sqrt(0.1) * shared
        X[:k, :n_a] += 2.0  # unmistakable group effect
        df = pd.DataFrame(X, index=[f"g{i}" for i in range(n_genes)], columns=cols)
        res = test_pathway_permutation_null(
            df, {"PW": df.index[:k]}, cols[:n_a], cols[n_a:], n_perm=300, seed=r
        )
        hits += res["perm_p_value"].iloc[0] < ALPHA
    assert hits / reps >= 0.8, f"power dropped to {hits / reps:.0%} on an obvious effect"


def test_pathway_test_reports_correlation_diagnostics() -> None:
    """The inflation factor and raw p-value must be reported for auditing."""
    rng = np.random.default_rng(5)
    cols = [f"s{i}" for i in range(6)]
    X = rng.standard_normal((500, 6))
    shared = rng.standard_normal(6)
    X[:25] = np.sqrt(0.6) * X[:25] + np.sqrt(0.4) * shared
    df = pd.DataFrame(X, index=[f"g{i}" for i in range(500)], columns=cols)
    res = test_pathway_permutation_null(df, {"PW": df.index[:25]}, cols[:3], cols[3:], n_perm=200)
    row = res.iloc[0]
    assert row["variance_inflation"] > 1.0
    assert 0.0 <= row["mean_intergene_corr"] <= 1.0
    assert row["perm_p_value"] >= row["perm_p_uncorrected"]


def test_adjudication_is_symmetric() -> None:
    """Identical evidence must be required to support and to refute H1."""
    strong, weak, big = 0.001, 0.90, 0.9
    assert adjudicate_evidence(strong, big, True) == "Supported"
    assert adjudicate_evidence(strong, -big, False) == "Refuted"
    # A non-significant result is Inconclusive whichever way it points.
    for direction, effect in ((True, big), (False, -big)):
        assert adjudicate_evidence(weak, effect, direction) == "Inconclusive"
    # p = 0.90 must never refute: absence of evidence is not evidence of absence.
    assert adjudicate_evidence(0.90, -0.25, False) == "Inconclusive"
    # Borderline evidence is Inconclusive in both directions.
    assert adjudicate_evidence(0.061, -0.98, False) == "Inconclusive"
    assert adjudicate_evidence(0.061, 0.98, True) == "Inconclusive"
    # A significant but negligible effect does not count as support.
    assert adjudicate_evidence(0.04, 0.05, True) == "Inconclusive"


def test_conflicting_modalities_do_not_resolve_to_refuted() -> None:
    """One refuting test must not override supporting evidence elsewhere."""
    from moth_omics.core.hypothesis import EvidenceItem, get_preset_cards, summarize_scorecard

    card = get_preset_cards()["CS1_PDAC"]
    items = [
        EvidenceItem(modality="Transcriptomics", test_name="pseudobulk DE",
                     statistic_summary="PDK4 log2FC 0.9", p_value=0.001, fdr_q_value=0.01,
                     effect_size=0.9, direction_matches_h1=True,
                     verdict=adjudicate_evidence(0.001, 0.9, True)),
        EvidenceItem(modality="Spatial MALDI-MSI", test_name="block permutation",
                     statistic_summary="27.3% vs 43.1%", p_value=0.001, fdr_q_value=0.01,
                     effect_size=-0.9, direction_matches_h1=False,
                     verdict=adjudicate_evidence(0.001, -0.9, False)),
    ]
    card_result = summarize_scorecard(card, items)
    assert card_result.overall_verdict == "Inconclusive"
    assert "Conflicting" in card_result.pivot_recommendation


def test_power_diagnostics_reach_the_stats_dict() -> None:
    """The underpowered flag must survive the wrapper, not die in the core.

    spatial_block_permutation_test computes `underpowered`, but the app reads
    run_generic_bivariate_msi's `stats` dict. If these keys are dropped there,
    the warning exists only in a dict nobody looks at and the user sees a bare
    p-value for a test resting on a handful of blocks.
    """
    from moth_omics.core.spatial_msi import SpatialIonCube, run_generic_bivariate_msi

    h = w = 24
    yy, xx = np.mgrid[0:h, 0:w]
    target = np.exp(-((yy - 6) ** 2 + (xx - 6) ** 2) / 10.0) * 100.0
    ref = np.exp(-((yy - 18) ** 2 + (xx - 18) ** 2) / 10.0) * 100.0
    cube = SpatialIonCube(
        sample_id="synth",
        source="synthetic",
        pos_shape=(h, w),
        neg_shape=(h, w),
        ions={"T": target, "R": ref},
        polarities={"T": "pos", "R": "pos"},
        target_mzs={"T": 571.23, "R": 871.57},
    )
    stats_row = run_generic_bivariate_msi(
        cube, target_ion_names=["T"], ref_ion_names=["R"], n_permutations=99
    )["stats"]

    for key in (
        "BlockPerm_Underpowered",
        "BlockPerm_NBlocks",
        "BlockPerm_BlockSize",
        "BlockPerm_BlockSizeAuto",
    ):
        assert key in stats_row, f"{key} dropped before reaching the UI"

    assert isinstance(bool(stats_row["BlockPerm_Underpowered"]), bool)
    assert int(stats_row["BlockPerm_NBlocks"]) >= 1


# --- directional scoring (proposal) ----------------------------------------

def test_direction_decides_the_verdict_not_significance() -> None:
    """The app previously set direction_matches_h1 = (sig_n > 0).

    That made "we found something" stand in for "it went the way we predicted",
    so identical magnitudes in opposite directions both scored Supported.
    """
    from moth_omics.core.hypothesis import HypothesisCard, score_marker_set

    card = HypothesisCard(
        id="t", title="t", domain="d", h1_statement="H1", h0_or_h2_statement="H2",
        marker_genes={"rubber": ["A", "B"]},
        predicted_directions={"rubber": "up"},
        gating_thresholds={"alpha": 0.05, "min_effect": 0.2},
    )
    clean = {"p_value": 0.80}
    up = score_marker_set(card, "rubber", 0.01, +1.4, clean)
    down = score_marker_set(card, "rubber", 0.01, -1.4, clean)

    assert up["verdict"] == "Supported"
    assert down["verdict"] == "Refuted"
    assert up["direction_matches_h1"] is True and down["direction_matches_h1"] is False


def test_unstated_direction_scores_inconclusive_not_supported() -> None:
    """With no prediction on file the module must decline, not guess."""
    from moth_omics.core.hypothesis import HypothesisCard, score_marker_set

    card = HypothesisCard(
        id="t", title="t", domain="d", h1_statement="H1", h0_or_h2_statement="H2",
        marker_genes={"rubber": ["A", "B"]},
        gating_thresholds={"alpha": 0.05, "min_effect": 0.2},
    )
    res = score_marker_set(card, "rubber", 1e-9, +9.0, {"p_value": 0.8})
    assert res["verdict"] == "Inconclusive"
    assert any("No predicted direction" in w for w in res["warnings"])


def test_failing_negative_controls_downgrade_support() -> None:
    """negative_control_genes was declared on every card and read by nothing."""
    from moth_omics.core.hypothesis import HypothesisCard, score_marker_set

    card = HypothesisCard(
        id="t", title="t", domain="d", h1_statement="H1", h0_or_h2_statement="H2",
        marker_genes={"rubber": ["A", "B"]},
        predicted_directions={"rubber": "up"},
        negative_control_genes=["ACTB"],
        gating_thresholds={"alpha": 0.05, "min_effect": 0.2},
    )
    res = score_marker_set(card, "rubber", 0.01, +1.4, {"p_value": 0.001})
    assert res["verdict"] == "Inconclusive"
    assert any("Negative controls moved" in w for w in res["warnings"])


def test_from_dict_tolerates_unknown_fields() -> None:
    """A bundle written by a newer release must not crash an older install."""
    from moth_omics.core.hypothesis import HypothesisCard

    data = {
        "id": "t", "title": "t", "domain": "d",
        "h1_statement": "H1", "h0_or_h2_statement": "H2",
        "a_field_from_the_future": 42,
    }
    with pytest.warns(RuntimeWarning, match="does not recognise"):
        card = HypothesisCard.from_dict(data)
    assert card.id == "t"
