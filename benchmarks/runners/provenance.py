"""Source fingerprints used by the benchmark archive producers."""
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def git_commit() -> str:
    """Identify the checkout that produced an archive."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_status() -> str:
    """Return the Git status recorded with the calculation."""
    try:
        return subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return "git metadata unavailable\n"


def text_sha256(text: str) -> str:
    """Hash the recorded Git status text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
