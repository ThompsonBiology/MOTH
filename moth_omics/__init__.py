"""MOTH: Multi-Omics Testing of Hypotheses."""

from __future__ import annotations

__version__ = "1.0.0"

_SSL_CONFIGURED = False


def configure_ssl() -> None:
    """Inject the OS certificate trust store into Python's ssl module once."""
    global _SSL_CONFIGURED
    if _SSL_CONFIGURED:
        return
    try:
        import truststore

        truststore.inject_into_ssl()
        _SSL_CONFIGURED = True
    except ImportError:
        _SSL_CONFIGURED = True


__all__ = ["__version__", "configure_ssl"]
