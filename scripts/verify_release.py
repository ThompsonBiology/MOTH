#!/usr/bin/env python3
"""Verify this release without a hosted CI service.

A Technology and Code reviewer wants to know three things: that the suite passes
on a machine that is not the author's, that the shipped container actually
builds and runs, and that the archive they downloaded is the one the authors
described. A continuous-integration badge answers the first two by assertion:
the reader trusts a log on a third-party service that the authors control and
that may outlive neither the paper nor the company.

This script answers all three locally, and the answer is a file the reviewer
produced themselves. Run it and attach the report.

    python scripts/verify_release.py              # everything available
    python scripts/verify_release.py --no-docker  # skip the container checks
    python scripts/verify_release.py --check      # verify MANIFEST.sha256 only

Exit status is 0 only if every check that ran passed. Checks that cannot run on
this machine (no Docker, no network) are reported as SKIPPED and do not fail the
run, because a reviewer without Docker has not found a defect.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict

ROOT = Path(__file__).resolve().parents[1]

# Files whose bytes are part of what is being published. Caches, build output,
# results and version control are excluded: they differ between machines and
# hashing them would make the manifest useless.
MANIFEST_INCLUDE = ("*.py", "*.md", "*.txt", "*.toml", "*.yml", "*.yaml",
                    "*.cfg", "*.json", "Dockerfile", ".dockerignore")
MANIFEST_EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv",
                         "results", "data", "cache", ".cache", "build", "dist", ".github", "archive"}
MANIFEST_EXCLUDE_NAMES = {"MANIFEST.sha256", "VERIFICATION_REPORT.md"}


@dataclass
class Check:
    name: str
    status: str                       # PASSED | FAILED | SKIPPED
    detail: str = ""
    lines: List[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def mark(self) -> str:
        return {"PASSED": "PASS", "FAILED": "FAIL", "SKIPPED": "SKIP"}[self.status]


def run(cmd: List[str], timeout: int = 1800, cwd: Optional[Path] = None):
    """Run a command, returning (returncode, combined output).

    The child is told to write UTF-8 and its output is read as UTF-8. On
    Windows both default to the console code page, which cannot represent some
    characters the test suite prints and would garble or abort the decode.
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd or ROOT), timeout=timeout, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"
    except FileNotFoundError:
        return 127, f"command not found: {cmd[0]}"


# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------

def check_environment() -> Check:
    t0 = time.time()
    lines = [
        f"Python           {platform.python_version()} ({platform.python_implementation()})",
        f"Interpreter      {sys.executable}",
        f"Platform         {platform.platform()}",
        f"Machine          {platform.machine()}",
    ]
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 11):
        return Check("Environment", "FAILED",
                     f"Python {major}.{minor} is below the supported floor of 3.11",
                     lines, time.time() - t0)
    return Check("Environment", "PASSED", f"Python {major}.{minor}", lines, time.time() - t0)


# ---------------------------------------------------------------------------
# 2. Dependencies resolve, and match the lock file where one applies
# ---------------------------------------------------------------------------

def check_dependencies() -> Check:
    t0 = time.time()

    # Read the installed set from the interpreter's
    # own metadata rather than by parsing `pip freeze`.
    #
    # In a conda environment pip freeze reports conda-installed packages as
    # `numpy @ file:///croot/numpy_1234/work` rather than `numpy==2.4.6`. A
    # parser that only looks for "==" therefore sees every conda package as
    # absent, and this check reported numpy, pandas and scipy missing on a
    # machine that had just run the full suite with them. Since the README tells
    # readers to install with conda, that failure was the common case rather
    # than the rare one.
    installed: Dict[str, str] = {}
    try:
        from importlib import metadata as _md

        for dist in _md.distributions():
            name = (dist.metadata["Name"] or "").strip()
            if name:
                installed[name.lower().replace("_", "-")] = dist.version or "unknown"
    except Exception as exc:
        return Check("Dependencies", "FAILED",
                     f"could not read installed packages: {type(exc).__name__}: {exc}",
                     [], time.time() - t0)

    if not installed:
        return Check("Dependencies", "FAILED",
                     "no installed packages could be read from this interpreter",
                     [f"interpreter: {sys.executable}"], time.time() - t0)

    req = ROOT / "requirements.txt"
    unbounded, missing = [], []
    if req.exists():
        for raw in req.read_text(encoding="utf-8").splitlines():
            line = raw.split("#")[0].strip()
            if not line:
                continue
            name = re.split(r"[<>=!~\[]", line)[0].strip().lower().replace("_", "-")
            if not any(op in line for op in ("==", ">=", "<=", "<", ">", "~=")):
                unbounded.append(line)
            if name and name not in installed:
                missing.append(name)

    lines = [f"Declared requirements   {len(req.read_text(encoding='utf-8').splitlines()) if req.exists() else 0} lines",
             f"Installed packages      {len(installed)}"]

    # Compare against the recorded lock, if one is shipped for this platform.
    locks = sorted(ROOT.glob("requirements-lock-*.txt"))
    drift: List[str] = []
    if locks:
        lock = locks[0]
        lines.append(f"Lock file               {lock.name}")
        for raw in lock.read_text(encoding="utf-8").splitlines():
            if "==" not in raw or raw.strip().startswith("#"):
                continue
            name, _, ver = raw.partition("==")
            key = name.strip().lower().replace("_", "-")
            got = installed.get(key)
            if got and got != ver.strip():
                drift.append(f"{key}: locked {ver.strip()}, installed {got}")
        lines.append(f"Differences from lock   {len(drift)}")
        for d in drift[:10]:
            lines.append(f"    {d}")
        if len(drift) > 10:
            lines.append(f"    ... and {len(drift) - 10} more")
    else:
        lines.append("Lock file               none shipped for this platform")

    if missing:
        return Check("Dependencies", "FAILED",
                     f"{len(missing)} declared package(s) are not installed: {', '.join(missing[:6])}",
                     lines, time.time() - t0)
    if unbounded:
        return Check("Dependencies", "FAILED",
                     f"{len(unbounded)} requirement(s) carry no version bound",
                     lines + [f"    {u}" for u in unbounded[:8]], time.time() - t0)

    detail = "all declared packages installed and bounded"
    if drift:
        detail += f"; {len(drift)} differ from the recorded lock (reported, not an error)"
    return Check("Dependencies", "PASSED", detail, lines, time.time() - t0)


# ---------------------------------------------------------------------------
# 3. The test suite
# ---------------------------------------------------------------------------

def check_tests() -> Check:
    t0 = time.time()
    rc, out = run([sys.executable, "-m", "pytest", "-q", "--no-header"], timeout=3600)
    tail = out.strip().splitlines()
    summary = next((l for l in reversed(tail) if " passed" in l or " failed" in l or " error" in l), "")

    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", summary)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", summary)) else 0
    errors = int(m.group(1)) if (m := re.search(r"(\d+) error", summary)) else 0
    skipped = int(m.group(1)) if (m := re.search(r"(\d+) skipped", summary)) else 0

    skip_reasons = [l.strip() for l in tail if l.strip().startswith("SKIPPED")]
    lines = [f"Passed   {passed}", f"Failed   {failed}", f"Errors   {errors}",
             f"Skipped  {skipped}"]
    if skip_reasons:
        lines.append("Skip reasons:")
        lines += [f"    {r}" for r in skip_reasons[:8]]

    if rc != 0 or failed or errors:
        lines.append("")
        lines.append("Last 25 lines of output:")
        lines += [f"    {l}" for l in tail[-25:]]
        return Check("Test suite", "FAILED",
                     f"{failed} failed, {errors} error(s), {passed} passed",
                     lines, time.time() - t0)
    return Check("Test suite", "PASSED", f"{passed} passed, {skipped} skipped",
                 lines, time.time() - t0)


# ---------------------------------------------------------------------------
# 4. The interface starts
# ---------------------------------------------------------------------------

def check_app_starts() -> Check:
    """In-process, so this needs no port, no container and no browser."""
    t0 = time.time()
    code = (
        "import sys;"
        "from streamlit.testing.v1 import AppTest;"
        "at = AppTest.from_file('moth_omics/app.py', default_timeout=240);"
        "at.run();"
        "exc = [str(e) for e in at.exception];"
        "print('TABS', len(at.tabs));"
        "print('EXC', exc);"
        "sys.exit(1 if exc else 0)"
    )
    rc, out = run([sys.executable, "-c", code], timeout=600)
    tabs = int(m.group(1)) if (m := re.search(r"TABS (\d+)", out)) else 0
    lines = [f"Tabs constructed   {tabs}"]
    if rc != 0:
        lines += [f"    {l}" for l in out.strip().splitlines()[-15:]]
        return Check("Interface starts", "FAILED", "the app raised on startup",
                     lines, time.time() - t0)
    if tabs < 6:
        return Check("Interface starts", "FAILED",
                     f"expected six analysis tabs, found {tabs}", lines, time.time() - t0)
    return Check("Interface starts", "PASSED", f"{tabs} tabs constructed, no exception",
                 lines, time.time() - t0)


# ---------------------------------------------------------------------------
# 5. The container builds, and the suite passes inside it
# ---------------------------------------------------------------------------

def check_docker(skip: bool) -> List[Check]:
    if skip:
        return [Check("Container build", "SKIPPED", "--no-docker was given"),
                Check("Suite inside container", "SKIPPED", "--no-docker was given")]
    if shutil.which("docker") is None:
        return [Check("Container build", "SKIPPED", "docker is not installed on this machine"),
                Check("Suite inside container", "SKIPPED", "docker is not installed on this machine")]

    t0 = time.time()
    rc, out = run(["docker", "build", "-t", "moth-omics:verify", "."], timeout=3600)
    if rc != 0:
        return [Check("Container build", "FAILED", "docker build failed",
                      [f"    {l}" for l in out.strip().splitlines()[-25:]], time.time() - t0),
                Check("Suite inside container", "SKIPPED", "image did not build")]
    build = Check("Container build", "PASSED", "image moth-omics:verify built",
                  [f"    {l}" for l in out.strip().splitlines()[-3:]], time.time() - t0)

    t1 = time.time()
    rc2, out2 = run(["docker", "run", "--rm", "moth-omics:verify", "pytest", "-q"], timeout=3600)
    tail = out2.strip().splitlines()
    summary = next((l for l in reversed(tail) if " passed" in l or " failed" in l), "")
    if rc2 != 0:
        return [build, Check("Suite inside container", "FAILED", summary or "suite failed in the image",
                             [f"    {l}" for l in tail[-25:]], time.time() - t1)]
    return [build, Check("Suite inside container", "PASSED", summary,
                         [f"    {summary}"], time.time() - t1)]


# ---------------------------------------------------------------------------
# 6. The archive is what it says it is
# ---------------------------------------------------------------------------

def _manifest_files() -> List[Path]:
    out: List[Path] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if set(rel.parts) & MANIFEST_EXCLUDE_DIRS:
            continue
        if any(part.endswith(".egg-info") for part in rel.parts):
            continue
        if rel.name in MANIFEST_EXCLUDE_NAMES:
            continue
        if any(rel.match(pat) for pat in MANIFEST_INCLUDE):
            out.append(path)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest() -> Check:
    t0 = time.time()
    files = _manifest_files()
    lines_out = [f"{_sha256(f)}  {f.relative_to(ROOT).as_posix()}" for f in files]
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    digest_of_digests = hashlib.sha256("\n".join(lines_out).encode()).hexdigest()
    return Check("Archive manifest", "PASSED",
                 f"{len(files)} files hashed; manifest digest {digest_of_digests[:16]}",
                 [f"Files hashed     {len(files)}",
                  f"Manifest digest  {digest_of_digests}",
                  "Written to       MANIFEST.sha256"], time.time() - t0)


def check_manifest() -> Check:
    t0 = time.time()
    man = ROOT / "MANIFEST.sha256"
    if not man.exists():
        return Check("Archive manifest", "SKIPPED", "no MANIFEST.sha256 shipped with this archive")

    recorded = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        if "  " in line:
            digest, _, rel = line.partition("  ")
            recorded[rel.strip()] = digest.strip()

    present = {f.relative_to(ROOT).as_posix(): f for f in _manifest_files()}
    changed = [r for r, d in recorded.items()
               if r in present and _sha256(present[r]) != d]
    missing = [r for r in recorded if r not in present]
    added = [r for r in present if r not in recorded]

    lines = [f"Recorded files   {len(recorded)}", f"Present files    {len(present)}",
             f"Changed          {len(changed)}", f"Missing          {len(missing)}",
             f"Not in manifest  {len(added)}"]
    for group, label in ((changed, "changed"), (missing, "missing"), (added, "unlisted")):
        for r in group[:8]:
            lines.append(f"    {label}: {r}")

    if changed or missing:
        return Check("Archive manifest", "FAILED",
                     f"{len(changed)} file(s) changed, {len(missing)} missing since the manifest was written",
                     lines, time.time() - t0)
    detail = f"all {len(recorded)} recorded files match"
    if added:
        detail += f"; {len(added)} file(s) present but unlisted"
    return Check("Archive manifest", "PASSED", detail, lines, time.time() - t0)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_report(checks: List[Check]) -> Path:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    failed = [c for c in checks if c.status == "FAILED"]
    skipped = [c for c in checks if c.status == "SKIPPED"]
    verdict = "FAILED" if failed else ("PASSED WITH SKIPS" if skipped else "PASSED")

    out = [
        "# MOTH release verification report",
        "",
        f"**Result: {verdict}**",
        "",
        f"- Generated: {now}",
        f"- Host: {platform.platform()} ({platform.machine()})",
        f"- Python: {platform.python_version()}",
        "",
        "This report was produced by `scripts/verify_release.py` on the machine named",
        "above. It is not a record of a build on a hosted service: every check below",
        "ran here, and anyone with the archive can regenerate it and compare.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in checks:
        detail = c.detail.replace("|", r"\|")
        out.append(f"| {c.name} | **{c.mark}** | {detail} |")

    out += ["", "## Detail", ""]
    for c in checks:
        out.append(f"### {c.name} — {c.mark}")
        out.append("")
        if c.seconds:
            out.append(f"_{c.seconds:.1f}s_")
            out.append("")
        if c.detail:
            out.append(c.detail)
            out.append("")
        if c.lines:
            out.append("```")
            out += c.lines
            out.append("```")
        out.append("")

    if skipped:
        out += ["## On the skipped checks", "",
                "A skipped check is not a failure. It means this machine could not run it:",
                "no Docker daemon, or no network for the two tests that download a public",
                "study. Running the script on a machine that has both turns the skips into",
                "passes and is the stronger result to report.", ""]

    path = ROOT / "VERIFICATION_REPORT.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-docker", action="store_true", help="skip the container checks")
    ap.add_argument("--check", action="store_true",
                    help="verify MANIFEST.sha256 and exit, running nothing else")
    ap.add_argument("--write-manifest", action="store_true",
                    help="(authors) regenerate MANIFEST.sha256 from the working tree")
    args = ap.parse_args()

    if args.check:
        c = check_manifest()
        print(f"[{c.mark}] {c.name}: {c.detail}")
        for line in c.lines:
            print("   ", line)
        return 1 if c.status == "FAILED" else 0

    if args.write_manifest:
        c = write_manifest()
        print(f"[{c.mark}] {c.name}: {c.detail}")
        return 0

    checks: List[Check] = []
    for fn in (check_environment, check_dependencies, check_tests, check_app_starts):
        c = fn()
        print(f"[{c.mark}] {c.name}: {c.detail}", flush=True)
        checks.append(c)

    for c in check_docker(args.no_docker):
        print(f"[{c.mark}] {c.name}: {c.detail}", flush=True)
        checks.append(c)

    c = check_manifest()
    print(f"[{c.mark}] {c.name}: {c.detail}", flush=True)
    checks.append(c)

    path = write_report(checks)
    failed = [x for x in checks if x.status == "FAILED"]
    print()
    print(f"Report written to {path.relative_to(ROOT)}")
    print("Result:", "FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
