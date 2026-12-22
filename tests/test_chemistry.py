"""Tests for chemical formula parsing, adducts, ppm/Da conversion, and low-mass warnings."""

from __future__ import annotations

import pytest

from moth_omics.core.chemistry import (
    calculate_adduct_mz,
    check_low_mass_artifact_risk,
    da_to_ppm,
    neutral_monoisotopic_mass,
    parse_formula,
    ppm_to_da,
)


def test_parse_formula_and_neutral_mass():
    counts = parse_formula("C55H72MgN4O5")
    assert counts == {"C": 55, "H": 72, "Mg": 1, "N": 4, "O": 5}
    assert neutral_monoisotopic_mass("C6H12O6") == pytest.approx(180.063388, abs=1e-4)
    assert neutral_monoisotopic_mass("C29H40O9") == pytest.approx(532.26723, abs=1e-4)

    with pytest.raises(ValueError):
        parse_formula("invalid-123")
    with pytest.raises(ValueError):
        parse_formula("C6H12Zz")


def test_adduct_calculations_match_reference_masses():
    assert calculate_adduct_mz("C55H74N4O5", "[M+H]+") == pytest.approx(871.5732, abs=1e-3)
    assert calculate_adduct_mz("C29H40O9", "[M+K]+") == pytest.approx(571.2304, abs=1e-3)
    assert calculate_adduct_mz("C29H40O9", "[M+Na]+") == pytest.approx(555.2565, abs=1e-3)
    assert calculate_adduct_mz("C3H6O3", "[M-H]-") == pytest.approx(89.0244, abs=1e-3)
    assert calculate_adduct_mz("C6H12O6", "[M+Cl]-") == pytest.approx(215.0328, abs=1e-3)


def test_ppm_da_round_trip():
    mz = 725.56
    da = ppm_to_da(mz, 50.0)
    assert da_to_ppm(mz, da) == pytest.approx(50.0, rel=1e-6)


def test_low_mass_artifact_warnings():
    dop_warns = check_low_mass_artifact_risk(176.0679, "Dopamine", otcd=False, high_res_ms=False)
    assert len(dop_warns) == 2
    assert "< 500 Da" in dop_warns[0]

    otcd_warns = check_low_mass_artifact_risk(176.0679, "Lactate", otcd=True, high_res_ms=False)
    assert otcd_warns == []

    sm_warns = check_low_mass_artifact_risk(725.56, "SM d34:1", otcd=False, high_res_ms=False)
    assert sm_warns == []
