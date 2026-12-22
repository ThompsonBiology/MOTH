"""Shared test fixtures.

Two tests in this suite contact external services. They are real integration
tests and should run whenever the service can actually serve them, but a
reviewer working offline, or running while a service is misbehaving, should see
them skipped rather than failed, so that a red suite always means a real defect.

Reachability is not the same as usability, and the
difference is not academic. On 2026-12-18 the Metabolomics Workbench REST API
answered every request with HTTP 200 and an empty body: `/factors`, `/summary`,
`/data`, `/analysis`, and the unrelated `/refmet` and `/compound` contexts all
returned `[]` or zero bytes, while the website served the study normally. The
host was reachable throughout, so a socket check passed, the tests ran, and they
failed inside the parsing code with "No factor metadata returned for ST004767".

That is a service outage presenting as success. `raise_for_status()` cannot see
it. A reviewer meeting it would reasonably conclude the package was broken.

So the guard now asks the API for something and checks it came back usable.
"""
from __future__ import annotations

import socket

import pytest

NETWORK_TIMEOUT_S = 4.0
API_TIMEOUT_S = 15.0

# A long-standing public study, used only to ask the API whether it is serving
# anything at all. Deliberately not one of the accessions under test: if this
# returns data and the study under test does not, that is a real finding about
# the study rather than about the service, and the test should fail and say so.
_WORKBENCH_CANARY = (
    "https://www.metabolomicsworkbench.org/rest/study/study_id/ST000001/summary"
)

# Resolved once per session: probing an unresponsive service repeatedly makes a
# bad run slow as well as red.
_api_usable_cache: dict[str, str | None] = {}


def _host_reachable(host: str, port: int = 443, timeout: float = NETWORK_TIMEOUT_S) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _workbench_unusable_reason() -> str | None:
    """Return why the Workbench API cannot serve this run, or None if it can."""
    if "workbench" in _api_usable_cache:
        return _api_usable_cache["workbench"]

    reason: str | None = None
    host = "www.metabolomicsworkbench.org"
    if not _host_reachable(host):
        reason = f"{host} is not reachable"
    else:
        try:
            import requests
            from moth_omics import configure_ssl

            configure_ssl()
            resp = requests.get(_WORKBENCH_CANARY, timeout=API_TIMEOUT_S)
            body = (resp.text or "").strip()
            if resp.status_code != 200:
                reason = f"Workbench API returned HTTP {resp.status_code}"
            elif not body or body in ("[]", "{}"):
                # The outage described above: a 200 carrying nothing.
                reason = (
                    "Workbench REST API is answering HTTP 200 with an empty body "
                    "for a known-good study (ST000001), so it cannot serve this "
                    "test. The website may still work; the API is the part that "
                    "is down."
                )
        except Exception as exc:  # network stack, TLS, DNS, timeouts
            reason = f"Workbench API probe failed: {type(exc).__name__}"

    _api_usable_cache["workbench"] = reason
    return reason


@pytest.fixture(scope="session")
def require_network():
    """Skip the calling test when the named host cannot serve it.

    For Metabolomics Workbench this checks that the API returns usable data, not
    merely that the host accepts a connection. Any other host falls back to a
    reachability check.

    Usage:
        def test_x(require_network):
            require_network("www.example.org")
    """

    def _require(host: str, port: int = 443) -> None:
        if "metabolomicsworkbench.org" in host:
            reason = _workbench_unusable_reason()
            if reason:
                pytest.skip(reason)
            return

        if not _host_reachable(host, port):
            pytest.skip(f"network unavailable: {host}:{port} not reachable")

    return _require
