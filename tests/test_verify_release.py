"""The verifier has to be verified.

`scripts/verify_release.py` is what replaces a hosted CI badge, so a reader's
confidence in this release rests on it. A verification script that silently
reports success is worse than no script at all, because it manufactures
assurance rather than withholding it. These tests check the two failure
directions that matter: that it detects a tampered archive, and that it does
not pass a check it never actually ran.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_release.py"


def _load():
    spec = importlib.util.spec_from_file_location("verify_release", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_release"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_script_exists_and_imports():
    assert SCRIPT.exists(), "verify_release.py is missing from the archive"
    mod = _load()
    for fn in ("check_environment", "check_dependencies", "check_tests",
               "check_app_starts", "check_docker", "check_manifest", "write_manifest"):
        assert hasattr(mod, fn), f"verify_release.py has no {fn}"


def test_manifest_is_shipped_and_currently_matches():
    """A release whose own manifest does not match is not a release."""
    assert (ROOT / "MANIFEST.sha256").exists(), (
        "MANIFEST.sha256 is not shipped, so an archive cannot be checked for tampering"
    )
    mod = _load()
    result = mod.check_manifest()
    assert result.status == "PASSED", f"{result.detail}\n" + "\n".join(result.lines)


def test_a_changed_file_is_detected(tmp_path):
    """The point of the manifest: one altered byte must be caught."""
    mod = _load()

    work = tmp_path / "moth-omics"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", "*.egg-info", "results", "data", ".cache",
        ".git", "build", "dist"))

    mod.ROOT = work
    before = mod.check_manifest()
    assert before.status == "PASSED", f"copy did not verify clean: {before.detail}"

    target = work / "moth_omics" / "core" / "hypothesis.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

    after = mod.check_manifest()
    assert after.status == "FAILED", "a modified source file was not detected"
    assert "hypothesis.py" in "\n".join(after.lines), (
        f"the altered file was not named in the report: {after.lines}"
    )


def test_a_deleted_file_is_detected(tmp_path):
    mod = _load()
    work = tmp_path / "moth-omics"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", "*.egg-info", "results", "data", ".cache",
        ".git", "build", "dist"))
    mod.ROOT = work

    (work / "moth_omics" / "core" / "scoring.py").unlink()
    result = mod.check_manifest()
    assert result.status == "FAILED", "a deleted source file was not detected"
    assert "scoring.py" in "\n".join(result.lines)


def test_skipped_docker_is_reported_as_skip_not_pass():
    """A check that did not run must never be reported as having passed."""
    mod = _load()
    checks = mod.check_docker(skip=True)
    assert len(checks) == 2
    for c in checks:
        assert c.status == "SKIPPED", (
            f"{c.name} reported {c.status} without running; a verification script "
            "that passes checks it did not perform is worse than none"
        )
        assert c.mark == "SKIP"


def test_report_states_failure_when_any_check_failed(tmp_path):
    """The headline verdict must not be PASSED when something failed."""
    mod = _load()
    mod.ROOT = tmp_path
    checks = [
        mod.Check("Environment", "PASSED", "fine"),
        mod.Check("Test suite", "FAILED", "3 failed"),
        mod.Check("Container build", "SKIPPED", "no docker"),
    ]
    path = mod.write_report(checks)
    text = path.read_text(encoding="utf-8")
    assert "**Result: FAILED**" in text, "a failed check did not produce a FAILED verdict"
    assert "**FAIL**" in text


def test_report_distinguishes_a_clean_pass_from_one_with_skips(tmp_path):
    mod = _load()
    mod.ROOT = tmp_path

    all_pass = [mod.Check("A", "PASSED", ""), mod.Check("B", "PASSED", "")]
    assert "**Result: PASSED**" in mod.write_report(all_pass).read_text(encoding="utf-8")

    with_skip = [mod.Check("A", "PASSED", ""), mod.Check("B", "SKIPPED", "no docker")]
    text = mod.write_report(with_skip).read_text(encoding="utf-8")
    assert "PASSED WITH SKIPS" in text, (
        "a run with skipped checks must not claim the same result as a complete one"
    )


def test_no_code_hosting_service_is_required():
    """The archive must not depend on a code host to install, run or verify.

    Scans only MOTH's own shipped files, via the same list the manifest uses.
    An earlier version walked the whole tree, which swept up any virtual
    environment created inside the package directory — exactly what the
    README's install instructions produce — and failed on third-party packages
    that mention a code host in their own source. The check belongs to what we
    ship, not to what we install beside it.
    """
    mod = _load()
    # `_manifest_files()` already excludes .venv, venv, caches, build output,
    # results and data, so the two stay in step by construction.
    discusses_the_policy = {"test_verify_release.py", "verify_release.py", "PATCH_NOTES.md"}

    offenders = []
    for path in mod._manifest_files():
        if path.suffix not in (".py", ".md", ".toml", ".yml", ".yaml", ".cfg"):
            continue
        if path.name in discusses_the_policy:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        if "github.com" in text or "gitlab.com" in text:
            offenders.append(str(path.relative_to(mod.ROOT)))
    assert not offenders, (
        "these shipped files still point at a code-hosting service: " + ", ".join(offenders)
    )


def test_every_text_file_is_opened_as_utf8():
    """Windows opens text files in the console code
    page, not UTF-8, unless told otherwise. Several sources and documents here
    contain characters such as >= and subscript 1, which that code page cannot
    always decode, so an unnamed encoding works on macOS and Linux and fails on
    Windows. Every text open, read and write in the package, the scripts and the
    tests names its encoding."""
    import ast

    files = [p for p in (ROOT / "moth_omics").rglob("*.py")]
    files += list((ROOT / "scripts").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    offenders = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw = {k.arg for k in node.keywords}
            if "encoding" in kw:
                continue
            f = node.func
            mode = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                mode = node.args[1].value
            for k in node.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mode = k.value.value
            text_mode = mode is None or "b" not in str(mode)
            is_text_io = (
                (isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"))
                or (isinstance(f, ast.Name) and f.id == "open" and text_mode)
                or (isinstance(f, ast.Attribute) and f.attr == "open"
                    and isinstance(f.value, ast.Name) and f.value.id == "gzip"
                    and mode is not None and "t" in str(mode))
            )
            if is_text_io:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, "text I/O without encoding=:\n" + "\n".join(offenders)
