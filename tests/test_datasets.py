"""Frozen external datasets.

The claim these tests have to defend is not "the cache works". It is that a
published bundle reproduces the numbers in the paper without a network call,
and that if the upstream deposit is ever revised, that fact surfaces instead of
quietly changing a reviewer's results.

So the central test monkeypatches `requests.get` to explode. Any code path that
touches the network during a snapshot-backed read fails loudly here rather than
a year from now on a reviewer's machine.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from moth_omics.core import datasets as ds
from moth_omics.core.tabular_omics import (
    fetch_metabolomics_workbench,
    fetch_metabolomics_workbench_analysis,
)

ACC = "ST999999"


def _factors_payload() -> bytes:
    recs = {}
    for i in range(6):
        sid = f"S{i+1}"
        recs[str(i)] = {
            "local_sample_id": sid,
            "mb_sample_id": f"MB{i+1}",
            "sample_source": "Plasma",
            "factors": "Disease Status:PDAC" if i < 3 else "Disease Status:Control",
        }
    return json.dumps(recs).encode()


def _data_payload() -> bytes:
    recs = {}
    for j, name in enumerate(["Lactate", "Glucose", "Citrate"]):
        recs[str(j)] = {
            "metabolite_name": name,
            "analysis_id": "AN999999",
            "units": "peak area",
            "DATA": {f"S{i+1}": float(100 + 10 * i + 5 * j) for i in range(6)},
        }
    return json.dumps(recs).encode()


@pytest.fixture
def snap(tmp_path: Path) -> Path:
    ds.save_snapshot(
        ACC,
        {f"{ACC}_factors.json": _factors_payload(), f"{ACC}_data.json": _data_payload()},
        urls={f"{ACC}_factors.json": "https://example.invalid/factors"},
        base=tmp_path,
        extra={"study_id": ACC, "source": "test fixture"},
    )
    return tmp_path


@pytest.fixture
def no_network(monkeypatch):
    """Any network call during the test fails the test."""
    def _boom(*a, **k):
        raise AssertionError(
            "a network call was made on a path that must read the frozen snapshot"
        )
    monkeypatch.setattr("requests.get", _boom)
    import moth_omics.core.tabular_omics as t
    monkeypatch.setattr(t.requests, "get", _boom)
    return _boom


# ---------------------------------------------------------------------------
# The snapshot itself
# ---------------------------------------------------------------------------

def test_roundtrip_and_hashes_recorded(snap):
    payloads, source = ds.load_snapshot(ACC, snap)
    assert set(payloads) == {f"{ACC}_factors.json", f"{ACC}_data.json"}
    assert source["accession"] == ACC
    assert source["captured_utc"].endswith("Z")
    for meta in source["files"].values():
        assert len(meta["sha256"]) == 64
        assert meta["bytes"] > 0


def test_a_tampered_snapshot_does_not_verify(snap):
    target = ds.snapshot_dir_for(ACC, snap) / f"{ACC}_data.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ds.SnapshotError, match="does not verify"):
        ds.verify_snapshot(ACC, snap)


def test_a_missing_file_does_not_verify(snap):
    (ds.snapshot_dir_for(ACC, snap) / f"{ACC}_factors.json").unlink()
    with pytest.raises(ds.SnapshotError, match="does not verify"):
        ds.verify_snapshot(ACC, snap)


def test_absent_snapshot_is_reported_not_invented(tmp_path):
    assert ds.have_snapshot("ST000000", tmp_path) is False
    with pytest.raises(ds.SnapshotError, match="no snapshot"):
        ds.verify_snapshot("ST000000", tmp_path)


def test_empty_payload_is_refused(tmp_path):
    with pytest.raises(ds.SnapshotError, match="empty snapshot"):
        ds.save_snapshot(ACC, {}, base=tmp_path)


# ---------------------------------------------------------------------------
# Drift: the failure this exists to prevent
# ---------------------------------------------------------------------------

def test_identical_live_data_is_not_drift(snap):
    live = {f"{ACC}_factors.json": _factors_payload(), f"{ACC}_data.json": _data_payload()}
    report = ds.compare_to_snapshot(ACC, live, snap)
    assert report["drifted"] is False
    assert all(f["identical"] for f in report["files"].values())


def test_a_revised_deposit_is_detected_as_drift(snap):
    """The silent-wrong-numbers case: upstream changed, same accession."""
    revised = json.loads(_data_payload())
    revised["0"]["DATA"]["S1"] = 999.0
    live = {f"{ACC}_factors.json": _factors_payload(),
            f"{ACC}_data.json": json.dumps(revised).encode()}
    report = ds.compare_to_snapshot(ACC, live, snap)
    assert report["drifted"] is True
    assert report["files"][f"{ACC}_data.json"]["identical"] is False
    assert report["files"][f"{ACC}_factors.json"]["identical"] is True


# ---------------------------------------------------------------------------
# The fetch path reads the snapshot and touches nothing
# ---------------------------------------------------------------------------

def test_study_fetch_uses_the_snapshot_without_any_network_call(snap, no_network):
    matrix_df, meta_df, info = fetch_metabolomics_workbench(
        ACC, prefer="snapshot", snapshot_base=snap
    )
    assert isinstance(matrix_df, pd.DataFrame) and not matrix_df.empty
    assert matrix_df.shape[1] == 3, f"expected three metabolites, got {matrix_df.shape}"
    assert len(meta_df) == 6
    assert info["provenance"]["source"] == "snapshot"
    assert info["provenance"]["captured_utc"]


def test_snapshot_provenance_carries_the_hashes(snap, no_network):
    _, _, info = fetch_metabolomics_workbench(ACC, prefer="snapshot", snapshot_base=snap)
    digests = info["provenance"]["sha256"]
    assert set(digests) == {f"{ACC}_factors.json", f"{ACC}_data.json"}
    assert all(len(d) == 64 for d in digests.values())


def test_missing_snapshot_says_so_rather_than_pretending(tmp_path, monkeypatch):
    """With no snapshot the run still proceeds, but the manifest records why."""
    calls = {"n": 0}

    class _Resp:
        content = _factors_payload()
        def raise_for_status(self): pass
        def json(self): return json.loads(_factors_payload())

    class _DataResp(_Resp):
        content = _data_payload()
        def json(self): return json.loads(_data_payload())

    def _fake_get(url, **k):
        calls["n"] += 1
        return _DataResp() if url.endswith("/data") else _Resp()

    import moth_omics.core.tabular_omics as t
    monkeypatch.setattr(t.requests, "get", _fake_get)

    _, _, info = fetch_metabolomics_workbench(ACC, prefer="snapshot", snapshot_base=tmp_path)
    assert calls["n"] == 2, "expected a live fetch when no snapshot is present"
    assert "snapshot_missing" in info["provenance"]
    assert "capture-dataset" in info["provenance"]["snapshot_missing"]


def test_prefer_live_reports_drift_instead_of_adopting_it(snap, monkeypatch):
    revised = json.loads(_data_payload())
    revised["0"]["DATA"]["S1"] = 1234.0
    revised_bytes = json.dumps(revised).encode()

    class _R:
        def __init__(self, content): self.content = content
        def raise_for_status(self): pass
        def json(self): return json.loads(self.content)

    import moth_omics.core.tabular_omics as t
    monkeypatch.setattr(
        t.requests, "get",
        lambda url, **k: _R(revised_bytes if url.endswith("/data") else _factors_payload()),
    )

    _, _, info = fetch_metabolomics_workbench(ACC, prefer="live", snapshot_base=snap)
    drift = info["provenance"]["snapshot_drift"]
    assert drift["drifted"] is True, "a revised deposit was not reported"
    assert drift["files"][f"{ACC}_data.json"]["identical"] is False


@pytest.mark.parametrize("bad", ["cached", "", "SNAPSHOT", None])
def test_prefer_is_validated(bad, snap):
    with pytest.raises((ValueError, TypeError, AttributeError)):
        fetch_metabolomics_workbench(ACC, prefer=bad, snapshot_base=snap)


def test_analysis_fetch_warns_when_the_analysis_is_not_in_the_snapshot(snap, monkeypatch):
    """A snapshot that lacks the requested analysis must not go quiet."""
    class _R:
        text = "not a real mwtab"
        content = _factors_payload()
        def raise_for_status(self): pass
        def json(self): return json.loads(_factors_payload())

    import moth_omics.core.tabular_omics as t
    monkeypatch.setattr(t.requests, "get", lambda url, **k: _R())

    with pytest.warns(RuntimeWarning, match="does not contain analysis"):
        try:
            fetch_metabolomics_workbench_analysis(
                "AN123456", ACC, prefer="snapshot", snapshot_base=snap
            )
        except Exception:
            pass  # the fake mwTab will not parse; the warning is what is under test


def test_copy_into_bundle_verifies_before_copying(snap, tmp_path):
    dest = ds.copy_snapshot_into(ACC, tmp_path / "bundle", base=snap)
    assert dest is not None and dest.is_dir()
    assert (dest / "SOURCE.json").is_file()
    assert (dest / f"{ACC}_data.json").is_file()


def test_copy_into_bundle_returns_none_when_there_is_nothing_to_copy(tmp_path):
    assert ds.copy_snapshot_into("ST000000", tmp_path / "bundle", base=tmp_path) is None


# ---------------------------------------------------------------------------
# A service that answers 200 with nothing
#
# Observed 2026-12-18: every Workbench REST endpoint returned HTTP 200 with an
# empty body while the website served studies normally. `raise_for_status()`
# cannot see that, a socket check cannot see it, and the suite failed inside
# the parser with a message naming the study. These tests pin the two fixes:
# the guard skips, and the error says which of the two things went wrong.
# ---------------------------------------------------------------------------

def test_empty_api_response_is_reported_as_an_outage_not_a_missing_study(monkeypatch):
    from moth_omics.core.tabular_omics import _no_factors_message
    import moth_omics.core.tabular_omics as t

    class _Empty:
        status_code = 200
        text = "[]"

    monkeypatch.setattr(t.requests, "get", lambda *a, **k: _Empty())
    msg = _no_factors_message("ST004767", [])
    assert "not serving data right now" in msg, msg
    assert "ST000001" in msg, "the message should name the known-good study it probed"
    assert "capture-dataset" in msg, "the message should name the way out"


def test_a_genuinely_absent_study_is_not_blamed_on_the_service(monkeypatch):
    from moth_omics.core.tabular_omics import _no_factors_message
    import moth_omics.core.tabular_omics as t

    class _Healthy:
        status_code = 200
        text = '[{"study_id": "ST000001"}]'

    monkeypatch.setattr(t.requests, "get", lambda *a, **k: _Healthy())
    msg = _no_factors_message("ST999999", [])
    assert "no records for this accession" in msg, msg
    assert "not serving data right now" not in msg


def test_records_present_but_malformed_says_so():
    from moth_omics.core.tabular_omics import _no_factors_message
    msg = _no_factors_message("ST004767", ["not-a-dict"])
    assert "none carried the expected fields" in msg, msg


def _load_conftest():
    """Load conftest.py by path, not by import.

    Importing it as a module only works when the project root happens to be on
    sys.path, which depends on how pytest was invoked and from where. That
    succeeded in one environment and raised ModuleNotFoundError in another on
    the same commit. Loading the file by its own path removes the dependency.
    """
    import importlib.util
    path = Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_moth_conftest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def test_network_guard_skips_when_the_api_serves_empty(monkeypatch):
    """The guard must treat a 200-with-nothing as unusable, not as available."""
    cf = _load_conftest()

    cf._api_usable_cache.clear()
    monkeypatch.setattr(cf, "_host_reachable", lambda *a, **k: True)

    class _Empty:
        status_code = 200
        text = "[]"

    import requests as _rq
    monkeypatch.setattr(_rq, "get", lambda *a, **k: _Empty())

    reason = cf._workbench_unusable_reason()
    cf._api_usable_cache.clear()
    assert reason is not None, "an API returning empty bodies was treated as usable"
    assert "empty body" in reason, reason


def test_network_guard_allows_a_healthy_api(monkeypatch):
    cf = _load_conftest()

    cf._api_usable_cache.clear()
    monkeypatch.setattr(cf, "_host_reachable", lambda *a, **k: True)

    class _Healthy:
        status_code = 200
        text = '[{"study_id": "ST000001", "study_title": "x"}]'

    import requests as _rq
    monkeypatch.setattr(_rq, "get", lambda *a, **k: _Healthy())

    reason = cf._workbench_unusable_reason()
    cf._api_usable_cache.clear()
    assert reason is None, f"a healthy API was skipped: {reason}"


def test_live_fetch_falls_back_to_snapshot_when_network_fails(snap, monkeypatch):
    import requests as _rq
    import moth_omics.core.tabular_omics as t

    def _fail(*a, **k):
        raise _rq.ConnectionError("simulated outage")

    monkeypatch.setattr(t.requests, "get", _fail)

    matrix_df, meta_df, info = fetch_metabolomics_workbench(
        ACC, prefer="live", fallback_to_snapshot=True, snapshot_base=snap
    )
    assert isinstance(matrix_df, pd.DataFrame) and not matrix_df.empty
    assert len(meta_df) == 6
    assert info["provenance"]["source"] == "snapshot_fallback"
    assert "simulated outage" in info["provenance"]["fallback_reason"]


def test_analysis_live_fetch_falls_back_to_snapshot_when_network_fails(tmp_path, monkeypatch):
    import requests as _rq
    import moth_omics.core.tabular_omics as t

    mwtab = (
        "MS_METABOLITE_DATA_START\n"
        "Samples\tS1\tS2\tS3\tS4\tS5\tS6\n"
        "Factors\tDisease Status:PDAC\tDisease Status:PDAC\tDisease Status:PDAC"
        "\tDisease Status:Control\tDisease Status:Control\tDisease Status:Control\n"
        "Lactate\t10\t12\t11\t5\t6\t4\n"
        "Glucose\t20\t19\t21\t40\t42\t38\n"
        "MS_METABOLITE_DATA_END\n"
    ).encode("utf-8")
    ds.save_snapshot(
        ACC,
        {f"{ACC}_factors.json": _factors_payload(), "AN999999_mwtab.txt": mwtab},
        urls={f"{ACC}_factors.json": "https://example.invalid/factors"},
        base=tmp_path,
    )

    def _fail(*a, **k):
        raise _rq.ConnectionError("simulated outage")

    monkeypatch.setattr(t.requests, "get", _fail)

    with pytest.warns(RuntimeWarning, match="local backup snapshot"):
        matrix_df, meta_df, qc_cv = fetch_metabolomics_workbench_analysis(
            "AN999999", ACC, prefer="live", fallback_to_snapshot=True, snapshot_base=tmp_path
        )
    assert matrix_df.shape == (6, 2)
    assert len(meta_df) == 6
    assert isinstance(qc_cv, pd.Series)
