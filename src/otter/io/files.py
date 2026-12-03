"""Shared file access for Otter examples and benchmark data."""

import hashlib
from pathlib import Path

import numpy as np


def repository_root(script_file: str | Path | None = None) -> Path:
    """Locate a source checkout from the working directory or the running script."""
    cwd = Path.cwd().resolve()
    candidates = list(Path(script_file).resolve().parents) if script_file else []
    candidates.extend((cwd, *cwd.parents))
    for root in candidates:
        if (root / "pyproject.toml").is_file() and (root / "src/otter").is_dir():
            return root
    raise FileNotFoundError(
        "Run from an Otter source checkout with its dependencies installed."
    )


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_npz(path: Path, *, sha256: str | None = None) -> dict[str, np.ndarray]:
    """Read a pickle-free archive, optionally verifying its SHA-256 digest."""
    if sha256 is not None and sha256_file(path) != sha256:
        raise RuntimeError(f"Checksum mismatch for {path}.")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)
