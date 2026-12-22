"""Tests for Hypothesis Cards, Evidence Scorecards, and presets."""

from __future__ import annotations

from moth_omics.core.hypothesis import (
    EvidenceItem,
    adjudicate_evidence,
    card_to_yaml,
    get_preset_cards,
    load_card_json,
    save_card_json,
    summarize_scorecard,
)


def test_adjudicate_evidence_rules():
    # Significant and substantial, in the predicted direction.
    assert adjudicate_evidence(p_value=0.004, effect_size=1.2, direction_matches_h1=True) == "Supported"
    # Significant and substantial, pointing the other way: the same bar refutes.
    assert adjudicate_evidence(p_value=0.004, effect_size=-1.2, direction_matches_h1=False) == "Refuted"
    assert adjudicate_evidence(p_value=0.35, effect_size=0.1, direction_matches_h1=True) == "Inconclusive"
    # Borderline evidence is Inconclusive whichever way it points. p = 0.0613 with
    # six samples is not grounds for refutation; absence of evidence is not
    # evidence of absence, and ruling out an effect needs an equivalence test.
    assert adjudicate_evidence(p_value=0.0613, effect_size=-0.98, direction_matches_h1=False) == "Inconclusive"
    assert adjudicate_evidence(p_value=0.0613, effect_size=0.98, direction_matches_h1=True) == "Inconclusive"
    assert adjudicate_evidence(p_value=0.80, effect_size=-0.05, direction_matches_h1=False) == "Inconclusive"


def test_cross_modal_conflict_is_not_resolved_as_refuted():
    card = get_preset_cards()["CS1_PDAC"]
    items = [
        EvidenceItem(
            modality="Transcriptomics",
            test_name="PDK4 Endocrine Pseudobulk",
            statistic_summary="Upregulated in CRTln",
            p_value=0.002,
            fdr_q_value=0.01,
            effect_size=1.3,
            direction_matches_h1=True,
            verdict="Supported",
        ),
        EvidenceItem(
            modality="Spatial MALDI-MSI",
            test_name="Islet Starved vs Non-Starved Death",
            statistic_summary="27.3% vs 43.1%",
            p_value=0.0613,
            fdr_q_value=None,
            effect_size=-0.98,
            direction_matches_h1=False,
            verdict=adjudicate_evidence(0.0613, -0.98, False),
        ),
    ]
    # The imaging result is not significant, so it cannot refute on its own.
    assert items[1].verdict == "Inconclusive"
    sc = summarize_scorecard(card, items)
    assert sc.overall_verdict == "Inconclusive"

    # Had the imaging result been significant in the opposite direction, the two
    # modalities would genuinely conflict, which is still not a refutation of H1.
    # The p-value is changed along with the verdict.
    # This test used to set a verdict computed at p = 0.001 on an item still
    # carrying p = 0.0613. The scorecard now re-reads every verdict against its
    # item's p-value after multiplicity correction, so the two must agree.
    items[1].p_value = 0.001
    items[1].verdict = adjudicate_evidence(0.001, -0.98, False)
    assert items[1].verdict == "Refuted"
    sc_conflict = summarize_scorecard(card, items)
    assert sc_conflict.overall_verdict == "Inconclusive"
    assert "Conflicting" in sc_conflict.pivot_recommendation


def test_presets_and_serialization_roundtrip(tmp_path):
    presets = get_preset_cards()
    assert set(presets.keys()) == {"CS1_PDAC", "CS2A_LACTUCA_LATICIFERS", "CS2B_GUAYULE_DROUGHT"}
    for card in presets.values():
        yml = card_to_yaml(card)
        assert "Charles" not in yml
        assert "Osei" not in yml
        assert "cPEI" not in yml
        assert "Hevea" not in yml
        assert "Catharanthus" not in yml
        assert "Asclepias" not in yml

    json_path = tmp_path / "cs1.json"
    save_card_json(presets["CS1_PDAC"], json_path)
    reloaded = load_card_json(json_path)
    assert reloaded == presets["CS1_PDAC"]
