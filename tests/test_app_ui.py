"""The interface has to start before it can be used.

Every other test in this suite exercises the library. None of them would notice
a NameError, a bad dict key or a broken import in `app.py`, because the Streamlit
script is never executed. These tests run it.

That matters for two reasons beyond the usual. The manuscript's Figure 1 is meant
to carry browser screenshots, so the app has to render before the figure can be
made. And the four design-stage checks are reachable only through the interface:
if the panel raises, the capabilities are in the package but not in the product.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "moth_omics" / "app.py")

# The app loads reference panels and builds six tabs on first paint, which is
# slower than a unit test but still well inside a sensible bound.
TIMEOUT = 120


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def test_app_starts_without_exception():
    at = _run()
    assert not at.exception, [str(e) for e in at.exception]


def test_all_six_tabs_are_constructed():
    at = _run()
    # The tab container is built once, at the bottom of the script.
    labels = [t.label for t in at.tabs] if hasattr(at, "tabs") else []
    assert len(labels) >= 6, f"expected six analysis tabs, found {labels}"


def test_design_stage_panel_renders():
    """The four new capabilities must be reachable, not merely importable."""
    at = _run()
    assert not at.exception, [str(e) for e in at.exception]

    text = " ".join(
        str(getattr(el, "value", "")) + " " + str(getattr(el, "label", ""))
        for el in list(at.subheader) + list(at.caption) + list(at.markdown) + list(at.metric)
    )
    assert "Design-Stage Checks" in text, "design-stage panel did not render"
    assert "Power" in text, "power report missing from the panel"
    assert "discriminate" in text.lower(), "discriminability check missing from the panel"


def test_fingerprint_is_shown_and_is_a_sha256():
    at = _run()
    codes = [str(c.value) for c in at.code]
    digests = [c.strip() for c in codes if len(c.strip()) == 64 and all(ch in "0123456789abcdef" for ch in c.strip())]
    assert digests, f"no SHA-256 digest rendered; code blocks were {codes[:3]}"


def test_power_widgets_exist_with_sane_defaults():
    at = _run()
    keys = {w.key for w in at.number_input}
    assert "dsg_n_per_group" in keys, f"sample-size input missing; found {keys}"
    assert "dsg_n_tests" in keys, f"test-count input missing; found {keys}"

    n_per = next(w for w in at.number_input if w.key == "dsg_n_per_group")
    assert n_per.value >= 2


@pytest.mark.parametrize("n_per_group", [3, 6, 24])
def test_changing_sample_size_does_not_break_the_panel(n_per_group):
    """The paper's own designs are n = 3 to 6; the panel must survive each."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    widget = next(w for w in at.number_input if w.key == "dsg_n_per_group")
    widget.set_value(n_per_group).run()
    assert not at.exception, [str(e) for e in at.exception]


def test_demo_dataset_loads_and_populates_the_scorecard():
    """The demo path is what a reviewer will click first, and what Figure 1 shows."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    btn = next((b for b in at.button if b.key == "btn_load_demo"), None)
    assert btn is not None, "demo loader button not found"
    btn.click().run()
    assert not at.exception, [str(e) for e in at.exception]

    verdicts = [str(m.value) for m in at.metric]
    assert any(v in ("Supported", "Refuted", "Inconclusive") for v in verdicts), (
        f"demo run produced no overall verdict; metrics were {verdicts[:8]}"
    )


def test_equivalence_panel_runs_once_module1_has_data():
    """TOST needs the group data, so it only becomes live after the demo loads."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    btn = next((b for b in at.button if b.key == "btn_load_demo"), None)
    assert btn is not None
    btn.click().run()
    assert not at.exception, [str(e) for e in at.exception]

    keys = {w.key for w in at.selectbox}
    assert "eq_set" in keys, f"equivalence marker-set selector absent after demo load; found {keys}"


def _demo_evidence_table(at):
    import pandas as pd
    for d in at.dataframe:
        v = d.value
        if isinstance(v, pd.DataFrame) and "verdict" in getattr(v, "columns", []):
            return v
    raise AssertionError("no evidence table rendered after the demo load")


def test_demo_exercises_all_three_verdicts():
    """A tool whose thesis is symmetric adjudication must be seen refuting.

    Before the demo card declared a direction that the synthetic data
    contradicts, the demo could produce Supported and Inconclusive but never
    Refuted, so the central capability was absent from its own demonstration
    and from the manuscript's Figure 1 screenshots.
    """
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    next(b for b in at.button if b.key == "btn_load_demo").click().run()
    assert not at.exception, [str(e) for e in at.exception]

    verdicts = set(_demo_evidence_table(at)["verdict"])
    for expected in ("Supported", "Refuted", "Inconclusive"):
        assert expected in verdicts, (
            f"demo scorecard never produces {expected!r}; got {sorted(verdicts)}"
        )


def test_the_refuted_item_is_refuted_for_the_right_reason():
    """Refuted must mean: significant, and in the direction opposite to H1."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    next(b for b in at.button if b.key == "btn_load_demo").click().run()
    ev = _demo_evidence_table(at)

    refuted = ev[ev["verdict"] == "Refuted"]
    assert not refuted.empty, "no Refuted verdict in the demo scorecard"
    for _, row in refuted.iterrows():
        assert row["direction_matches_h1"] is False or row["direction_matches_h1"] == False, (
            f"{row['test_name']} is Refuted but direction_matches_h1 is "
            f"{row['direction_matches_h1']!r}; a refutation must oppose H1"
        )
        assert row["p_value"] is not None and float(row["p_value"]) < 0.05, (
            f"{row['test_name']} is Refuted at p={row['p_value']!r}; the rule is "
            "symmetric, so refuting needs the same significance as supporting"
        )


def test_discriminability_check_runs_on_the_demo_card():
    """The demo must exercise the design-stage check, not report it unavailable."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    next(b for b in at.button if b.key == "btn_load_demo").click().run()
    assert not at.exception, [str(e) for e in at.exception]

    text = " ".join(
        str(getattr(el, "value", "")) for el in list(at.warning) + list(at.info) + list(at.success)
    )
    assert "H2 declares no marker genes" not in text, (
        "the demo card still supplies no H2 markers, so the discriminability "
        "panel reports itself unavailable instead of demonstrating anything"
    )
    # It should also say something substantive: the demo is built so that the
    # glycolytic markers cannot discriminate and the phenylpropanoid ones are
    # decisive, which is the whole point of showing the check.
    assert "decisive" in text.lower(), (
        f"discriminability ran but reported no decisive markers; panel text was: {text[:300]}"
    )


# --------------------------------------------------------------------------
# Three faults found from screenshots of the
# running app, none of which the tests above could see.
# --------------------------------------------------------------------------

def _loaded_demo():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    next(b for b in at.button if b.key == "btn_load_demo").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_start_tab_shows_the_card_that_is_actually_loaded():
    """Keyed Streamlit text boxes ignore a later value=, so after loading the
    demo the Start tab went on showing the blank template's title and
    hypotheses, and saving would have written them over the demo card."""
    at = _loaded_demo()
    card = at.session_state["card"]
    assert at.text_input(key="h_title").value == card.title
    assert at.text_area(key="h_h1").value == card.h1_statement
    assert at.text_area(key="h_h0").value == card.h0_or_h2_statement
    assert "Demo" in card.title


def test_switching_template_refills_the_start_tab():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.selectbox(key="template_choice").select("CS2A_LACTUCA_LATICIFERS").run()
    assert not at.exception, [str(e) for e in at.exception]
    card = at.session_state["card"]
    assert card.id == "CS2A_LACTUCA_LATICIFERS"
    assert at.text_area(key="h_h1").value == card.h1_statement


def test_saving_the_charter_keeps_the_loaded_card_text():
    at = _loaded_demo()
    before = at.session_state["card"].h1_statement
    next(b for b in at.button if b.key == "btn_save_card").click().run()
    assert at.session_state["card"].h1_statement == before


def test_equivalence_panel_finds_the_marker_genes_on_the_demo():
    """Module 1 stores its matrix samples x genes. The panel looked for genes
    among sample names and reported every set as missing its genes."""
    at = _loaded_demo()
    captions = " ".join(str(c.value) for c in at.caption)
    assert "fewer than two of its genes" not in captions
    labels = [m.label for m in at.metric]
    assert "TOST p (equivalence)" in labels
    # Glycolysis differs by about 2 log units against a 0.5 bound in the demo:
    # the whole interval lies outside the bound, so the answer is Different.
    verdict = next(m.value for m in at.metric if m.label == "Verdict")
    assert verdict == "Different"
    assert any("90% CI" in str(c.value) for c in at.caption)


def test_scorecard_shows_each_effect_beside_its_unit():
    at = _loaded_demo()
    ev = next(d.value for d in at.dataframe
              if isinstance(d.value, pd.DataFrame) and "verdict" in d.value.columns)
    cols = list(ev.columns)
    assert cols.index("effect_unit") == cols.index("effect_size") + 1
