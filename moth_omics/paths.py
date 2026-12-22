"""Portable path resolution across local checkouts, Docker, and installed packages."""

from __future__ import annotations

import os
from pathlib import Path


def get_repo_root() -> Path:
    """Return the package repository root when running from a source checkout."""
    pkg_parent = Path(__file__).resolve().parents[1]
    if (pkg_parent / "pyproject.toml").exists():
        return pkg_parent
    return Path.cwd()


def _resolve_subdir(env_var: str, folder_name: str, create: bool = False) -> Path:
    env_val = os.environ.get(env_var)
    if env_val:
        path = Path(env_val).expanduser()
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    docker_path = Path("/app") / folder_name
    if Path("/app").exists() and docker_path.exists():
        return docker_path

    repo_root = get_repo_root()
    local_path = repo_root / folder_name
    if (repo_root / "pyproject.toml").exists() or local_path.exists():
        if create:
            local_path.mkdir(parents=True, exist_ok=True)
        return local_path

    cwd_path = Path.cwd() / folder_name
    if cwd_path.exists():
        return cwd_path

    fallback = Path.home() / ".cache" / "moth-omics" / folder_name
    if create:
        fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_data_dir(create: bool = False) -> Path:
    """Return the workspace data directory (`MOTH_DATA_DIR` -> `/app/data` -> `<repo>/data`)."""
    return _resolve_subdir("MOTH_DATA_DIR", "data", create=create)


def get_cache_dir(create: bool = True) -> Path:
    """Return the workspace cache directory (`MOTH_CACHE_DIR` -> `/app/cache` -> `<repo>/cache`)."""
    return _resolve_subdir("MOTH_CACHE_DIR", "cache", create=create)


def get_pdac_raw_dir() -> Path:
    """Locate optional large PDAC `.h5ad` / `.imzML` cohorts if present locally."""
    env_val = os.environ.get("MOTH_PDAC_DATA_DIR")
    if env_val:
        return Path(env_val).expanduser()

    candidates = [
        get_data_dir() / "cs1_pdac",
        get_data_dir(),
        Path("/app/data"),
    ]
    for cand in candidates:
        if cand.exists() and (any(cand.glob("*.h5ad")) or (cand / "T2-pos.imzML").exists()):
            return cand
    return get_data_dir()
