"""Frozen snapshots of external public datasets.

MOTH's one remaining external dependency is Metabolomics Workbench, which
Case Study 1's plasma arm fetches at run time. That is usually described as an
availability problem: the service goes down, the bundle stops working. It has a
worse failure mode than that.

A depositor can revise a study after publication. Workbench serves the current
version at a stable accession, so a reviewer running the bundle a year from now
may get different numbers from the ones in the paper, with nothing anywhere
saying so. The run succeeds. The figures differ. That is harder to catch than an
outage and much harder to explain.

So a snapshot is the default here, not a fallback. A bundle carries the exact
payload the analysis used, with a SHA-256 for each file and a record of when it
was captured. Reproducing the paper reads the snapshot and needs no network at
all. Checking whether upstream has since changed is a separate, explicit act
(`prefer="live"`), and it reports the difference rather than silently adopting
it.

The practical division:

- `capture_workbench_snapshot()` runs once, by an author, while the service is
  up, and writes the snapshot into the package.
- `load_snapshot()` runs everywhere else, verifies the hashes, and never touches
  the network.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "snapshot_root",
    "snapshot_dir_for",
    "have_snapshot",
    "save_snapshot",
    "load_snapshot",
    "verify_snapshot",
    "capture_workbench_snapshot",
    "copy_snapshot_into",
    "SnapshotError",
    "SnapshotDrift",
]

SOURCE_FILE = "SOURCE.json"


class SnapshotError(RuntimeError):
    """A snapshot is missing, incomplete, or does not match its recorded hashes."""


class SnapshotDrift(RuntimeError):
    """Live data differs from the captured snapshot."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def snapshot_root(base: Optional[Path] = None) -> Path:
    """Where snapshots live: inside the package, so they travel with it."""
    if base is not None:
        return Path(base)
    return Path(__file__).resolve().parent.parent / "datasets"


def snapshot_dir_for(accession: str, base: Optional[Path] = None) -> Path:
    return snapshot_root(base) / str(accession).strip().upper()


def have_snapshot(accession: str, base: Optional[Path] = None) -> bool:
    return (snapshot_dir_for(accession, base) / SOURCE_FILE).is_file()


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def save_snapshot(
    accession: str,
    payloads: Dict[str, bytes],
    *,
    urls: Optional[Dict[str, str]] = None,
    note: str = "",
    base: Optional[Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write `payloads` plus a SOURCE.json recording hashes and provenance.

    `payloads` maps a file name to its raw bytes, exactly as received. Storing
    the raw response rather than a parsed frame is deliberate: a parser change
    must not silently alter what the snapshot is a snapshot of.
    """
    if not payloads:
        raise SnapshotError("refusing to write an empty snapshot")

    target = snapshot_dir_for(accession, base)
    target.mkdir(parents=True, exist_ok=True)

    files: Dict[str, Any] = {}
    for name, raw in payloads.items():
        if not isinstance(raw, (bytes, bytearray)):
            raise SnapshotError(f"payload {name!r} is {type(raw).__name__}, expected bytes")
        (target / name).write_bytes(raw)
        files[name] = {
            "sha256": _sha256_bytes(bytes(raw)),
            "bytes": len(raw),
            "url": (urls or {}).get(name, ""),
        }

    source: Dict[str, Any] = {
        "accession": str(accession).strip().upper(),
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
        "note": note or (
            "Captured so that this analysis reproduces the published numbers "
            "without a network call, and so that any later change upstream is "
            "detectable rather than silent."
        ),
    }
    if extra:
        source.update(extra)

    (target / SOURCE_FILE).write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Reading and checking
# ---------------------------------------------------------------------------

def verify_snapshot(accession: str, base: Optional[Path] = None) -> Dict[str, Any]:
    """Check every recorded file is present and hashes to its recorded digest."""
    d = snapshot_dir_for(accession, base)
    src = d / SOURCE_FILE
    if not src.is_file():
        raise SnapshotError(f"no snapshot for {accession} at {d}")

    source = json.loads(src.read_text(encoding="utf-8"))
    recorded = source.get("files", {})
    if not recorded:
        raise SnapshotError(f"snapshot for {accession} records no files")

    missing, changed = [], []
    for name, meta in recorded.items():
        path = d / name
        if not path.is_file():
            missing.append(name)
            continue
        if _sha256_bytes(path.read_bytes()) != meta.get("sha256"):
            changed.append(name)

    if missing or changed:
        raise SnapshotError(
            f"snapshot for {accession} does not verify: "
            f"{len(missing)} missing ({', '.join(missing[:4])}), "
            f"{len(changed)} altered ({', '.join(changed[:4])})"
        )
    return source


def load_snapshot(
    accession: str, base: Optional[Path] = None
) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    """Return `({filename: raw bytes}, SOURCE.json)` after verifying hashes."""
    source = verify_snapshot(accession, base)
    d = snapshot_dir_for(accession, base)
    payloads = {name: (d / name).read_bytes() for name in source["files"]}
    return payloads, source


def compare_to_snapshot(
    accession: str, live: Dict[str, bytes], base: Optional[Path] = None
) -> Dict[str, Any]:
    """Report how freshly fetched bytes differ from the stored snapshot.

    Returns a dict with `drifted` (bool) and the per-file comparison. This is
    the honest form of a refresh: it tells you upstream moved, and leaves the
    decision to adopt it with a person.
    """
    source = verify_snapshot(accession, base)
    recorded = source["files"]
    per_file, drifted = {}, False
    for name, raw in live.items():
        want = recorded.get(name, {}).get("sha256")
        got = _sha256_bytes(raw)
        same = (want == got)
        drifted = drifted or not same
        per_file[name] = {
            "snapshot_sha256": want, "live_sha256": got, "identical": same,
            "snapshot_bytes": recorded.get(name, {}).get("bytes"), "live_bytes": len(raw),
        }
    for name in recorded:
        if name not in live:
            drifted = True
            per_file[name] = {"snapshot_sha256": recorded[name].get("sha256"),
                              "live_sha256": None, "identical": False,
                              "note": "present in the snapshot, not returned live"}
    return {"accession": accession, "captured_utc": source.get("captured_utc"),
            "drifted": drifted, "files": per_file}


# ---------------------------------------------------------------------------
# Capturing (authors only; this is the one step that needs the network)
# ---------------------------------------------------------------------------

def capture_workbench_snapshot(
    study_id: str,
    analysis_id: Optional[str] = None,
    *,
    base: Optional[Path] = None,
    timeout: int = 60,
) -> Path:
    """Fetch a Workbench study once and freeze it into the package.

    Run while the service is reachable. Afterwards nothing in MOTH needs it.
    """
    import requests
    from moth_omics.core.tabular_omics import METWORKBENCH_BASE, configure_ssl

    study = str(study_id).strip().upper()
    configure_ssl()

    payloads: Dict[str, bytes] = {}
    urls: Dict[str, str] = {}

    def _get(url: str, name: str) -> None:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        if not resp.content:
            raise SnapshotError(f"{url} returned an empty body; refusing to freeze it")
        payloads[name] = resp.content
        urls[name] = url

    _get(f"{METWORKBENCH_BASE}/{study}/factors", f"{study}_factors.json")
    _get(f"{METWORKBENCH_BASE}/{study}/data", f"{study}_data.json")

    extra: Dict[str, Any] = {"study_id": study, "source": "NIH Metabolomics Workbench"}
    if analysis_id:
        analysis = str(analysis_id).strip().upper()
        _get(
            f"https://www.metabolomicsworkbench.org/rest/study/analysis_id/{analysis}/mwtab",
            f"{analysis}_mwtab.txt",
        )
        extra["analysis_id"] = analysis

    return save_snapshot(study, payloads, urls=urls, base=base, extra=extra)


def copy_snapshot_into(accession: str, dest_root: Path, base: Optional[Path] = None) -> Optional[Path]:
    """Copy a verified snapshot into a reproducibility bundle.

    Returns the destination, or None when no snapshot exists, so the caller can
    record in the manifest that the bundle will need the network.
    """
    if not have_snapshot(accession, base):
        return None
    verify_snapshot(accession, base)
    src = snapshot_dir_for(accession, base)
    dest = Path(dest_root) / "datasets" / str(accession).strip().upper()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest
