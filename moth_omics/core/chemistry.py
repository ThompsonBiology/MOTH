"""Exact-mass chemistry calculator, adduct resolver, and artifact checks."""

from __future__ import annotations

import re
from typing import Dict, List

ELECTRON_MASS: float = 0.0005485799

ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.0078250322,
    "C": 12.0000000000,
    "N": 14.0030740044,
    "O": 15.9949146196,
    "F": 18.9984031627,
    "Na": 22.9897692820,
    "Mg": 23.9850416970,
    "P": 30.9737619984,
    "S": 31.9720711744,
    "Cl": 34.9688526820,
    "K": 38.9637064864,
    "Ca": 39.9625908630,
    "Fe": 55.9349363300,
    "Br": 78.9183376000,
    "I": 126.9044719000,
}

SUPPORTED_ADDUCTS: List[str] = [
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M+Cl]-",
    "[M]+",
]

_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_VALID_FORMULA_RE = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")


def parse_formula(formula: str) -> Dict[str, int]:
    """Parse a standard chemical formula string into element counts."""
    cleaned = formula.strip()
    if not cleaned or not _VALID_FORMULA_RE.match(cleaned):
        raise ValueError(f"Invalid chemical formula syntax: {formula!r}")

    counts: Dict[str, int] = {}
    for element, qty_str in _TOKEN_RE.findall(cleaned):
        if element not in ATOMIC_MASSES:
            raise ValueError(f"Unsupported element {element!r} in formula {formula!r}")
        qty = int(qty_str) if qty_str else 1
        if qty <= 0:
            raise ValueError(f"Non-positive stoichiometric count in {formula!r}")
        counts[element] = counts.get(element, 0) + qty
    return counts


def neutral_monoisotopic_mass(formula: str) -> float:
    """Calculate the neutral monoisotopic mass in Daltons."""
    counts = parse_formula(formula)
    return sum(ATOMIC_MASSES[elem] * count for elem, count in counts.items())


def calculate_adduct_mz(formula: str, adduct: str) -> float:
    """Compute exact m/z for common MALDI-MSI and ESI-MS adducts."""
    neutral = neutral_monoisotopic_mass(formula)
    adduct_norm = adduct.strip()
    if adduct_norm == "[M+H]+":
        return neutral + ATOMIC_MASSES["H"] - ELECTRON_MASS
    if adduct_norm == "[M+Na]+":
        return neutral + ATOMIC_MASSES["Na"] - ELECTRON_MASS
    if adduct_norm == "[M+K]+":
        return neutral + ATOMIC_MASSES["K"] - ELECTRON_MASS
    if adduct_norm == "[M-H]-":
        return neutral - ATOMIC_MASSES["H"] + ELECTRON_MASS
    if adduct_norm == "[M+Cl]-":
        return neutral + ATOMIC_MASSES["Cl"] + ELECTRON_MASS
    if adduct_norm == "[M]+":
        return neutral - ELECTRON_MASS
    raise ValueError(f"Unsupported adduct {adduct!r}. Supported: {SUPPORTED_ADDUCTS}")


def ppm_to_da(mz: float, ppm: float) -> float:
    """Convert a mass tolerance in ppm to Daltons at a given m/z."""
    return abs(mz) * float(ppm) * 1e-6


def da_to_ppm(mz: float, da: float) -> float:
    """Convert a mass tolerance in Daltons to ppm at a given m/z."""
    if mz <= 0:
        raise ValueError("m/z must be positive")
    return (abs(da) / float(mz)) * 1e6


def check_low_mass_artifact_risk(
    mz: float,
    name: str = "",
    otcd: bool = False,
    high_res_ms: bool = False,
) -> List[str]:
    """Flag <500 Da MALDI matrix cluster and labile ischemia artifact risks.

    Follows Buchberger et al. (2018) recommendations: conventional MALDI without
    on-tissue chemical derivatization (OTCD) or FT-ICR/TIMS resolution suffers
    matrix background interference below m/z 500, and small-molecule amines or
    energy nucleotides degrade rapidly during warm ischemia.
    """
    warnings: List[str] = []
    label = name or f"m/z {mz:.4f}"
    if mz < 500.0 and not (otcd or high_res_ms):
        warnings.append(
            f"{label} (m/z {mz:.4f} < 500 Da): High risk of MALDI matrix cluster "
            "interference without OTCD or high-resolution FT-ICR/TIMS mass separation "
            "(Buchberger et al., 2018)."
        )
    lower_name = name.lower()
    if any(k in lower_name for k in ("dopamine", "serotonin", "atp", "adp", "amp")):
        warnings.append(
            f"{label}: Labile biogenic amine or nucleotide metabolite; verify against "
            "vascular perfusion / post-mortem ischemia artifacts and matrix interference."
        )
    return warnings


ONCOLOGY_PDAC_PANEL: List[Dict] = [
    {
        "name": "SM d34:1",
        "formula": "C39H79N2O6P",
        "adduct": "[M+Na]+",
        "mz": 725.56,
        "polarity": "pos",
        "role": "Endocrine core membrane lipid marker (surviving mass)",
    },
    {
        "name": "PC 36:1",
        "formula": "C44H86NO8P",
        "adduct": "[M+H]+",
        "mz": 788.6,
        "polarity": "pos",
        "role": "Phosphatidylcholine structural reference lipid",
    },
    {
        "name": "Heme b",
        "formula": "C34H32FeN4O4",
        "adduct": "[M]+",
        "mz": 616.177,
        "polarity": "pos",
        "role": "Vascular exclusion marker (ion-suppression control)",
    },
    {
        "name": "Ceramide d34:1",
        "formula": "C34H67NO3",
        "adduct": "[M+Na]+",
        "mz": 560.501,
        "polarity": "pos",
        "role": "Lipotoxic / senescent halo lipid marker",
    },
    {
        "name": "LPC 20:3",
        "formula": "C28H52NO7P",
        "adduct": "[M+H]+",
        "mz": 546.357,
        "polarity": "pos",
        "role": "Terminal membrane rupture / necrosis marker",
    },
    {
        "name": "Hypoxanthine",
        "formula": "C5H4N4O",
        "adduct": "[M+K]+",
        "mz": 175.002,
        "polarity": "pos",
        "role": "Purine/ATP breakdown marker (paired with high-mass lipids)",
    },
    {
        "name": "Dopamine (exploratory)",
        "formula": "C8H11NO2",
        "adduct": "[M+Na]+",
        "mz": 176.0679,
        "polarity": "pos",
        "role": "Replaced low-mass islet marker (<500 Da matrix-noise risk)",
    },
    {
        "name": "Glucose",
        "formula": "C6H12O6",
        "adduct": "[M+Cl]-",
        "mz": 215.03,
        "polarity": "neg",
        "role": "Primary local hexose supply axis (X-gate)",
    },
    {
        "name": "Lactate",
        "formula": "C3H6O3",
        "adduct": "[M-H]-",
        "mz": 89.02,
        "polarity": "neg",
        "role": "Glycolytic / Warburg exhaust axis (Y-gate)",
    },
    {
        "name": "15-HETE",
        "formula": "C20H32O3",
        "adduct": "[M+HCOO]-",
        "mz": 365.236,
        "polarity": "neg",
        "role": "Oxylipin SASP inflammation halo marker",
    },
    {
        "name": "Taurine",
        "formula": "C2H7NO3S",
        "adduct": "[M-H]-",
        "mz": 124.007,
        "polarity": "neg",
        "role": "Osmotic spillage necrosis marker",
    },
]

PLANT_LATICIFER_PANEL: List[Dict] = [
    {
        "name": "Guayulin A",
        "formula": "C24H28O3",
        "adduct": "[M+K]+",
        "mz": round(calculate_adduct_mz("C24H28O3", "[M+K]+"), 4),
        "polarity": "pos",
        "role": "Sesquiterpene ester in guayule (Parthenium argentatum) bark resin",
    },
    {
        "name": "Argentatin A",
        "formula": "C30H48O4",
        "adduct": "[M+K]+",
        "mz": round(calculate_adduct_mz("C30H48O4", "[M+K]+"), 4),
        "polarity": "pos",
        "role": "Cycloartane triterpene characteristic of guayule resin",
    },
    {
        "name": "Lactucin",
        "formula": "C15H16O5",
        "adduct": "[M+K]+",
        "mz": round(calculate_adduct_mz("C15H16O5", "[M+K]+"), 4),
        "polarity": "pos",
        "role": "Sesquiterpene lactone marker in Lactuca/Taraxacum laticifers",
    },
    {
        "name": "Pheophytin a",
        "formula": "C55H74N4O5",
        "adduct": "[M+H]+",
        "mz": round(calculate_adduct_mz("C55H74N4O5", "[M+H]+"), 4),
        "polarity": "pos",
        "role": "Chlorophyll derivative / mesophyll parenchyma control",
    },
    {
        "name": "Chlorophyll a",
        "formula": "C55H72MgN4O5",
        "adduct": "[M+K]+",
        "mz": round(calculate_adduct_mz("C55H72MgN4O5", "[M+K]+"), 4),
        "polarity": "pos",
        "role": "Photosynthetic mesophyll localization control",
    },
]
