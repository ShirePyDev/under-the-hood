"""Save a result together with what is needed to reproduce it.

Use it from any stage script:

    from lab.record import save_result

    save_result("00_roc_toy", "baseline", {"auroc": auroc, "fpr": fpr}, seed=0)

This writes 00_roc_toy/results/baseline.json. Next to your values it stores
the seed, the git commit, whether the code had uncommitted changes, the time,
and the versions of Python and the main packages.
"""

from __future__ import annotations

import json
import platform
import subprocess
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("numpy", "scipy", "scikit-learn", "matplotlib", "torch", "transformers")


def _git(*args: str) -> str:
    # --no-optional-locks: reading the status never writes to .git.
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _uncommitted_changes() -> list[str]:
    # Saved results and figures are outputs, not code, so they do not count.
    lines = _git("status", "--porcelain").splitlines()
    return [line for line in lines if "/results/" not in line and "/figures/" not in line]


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _to_json(obj):
    # NumPy scalars and arrays have .tolist(); anything else is a mistake.
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"cannot save a {type(obj).__name__} as JSON")


def save_result(stage: str, name: str, values: dict, *, seed: int) -> Path:
    """Write <stage>/results/<name>.json and return its path."""
    changes = _uncommitted_changes()
    if changes:
        warnings.warn(
            f"{len(changes)} uncommitted change(s): the saved commit does not "
            "fully describe this run. Commit before producing a final result.",
            stacklevel=2,
        )
    record = {
        "stage": stage,
        "name": name,
        "values": values,
        "seed": seed,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(changes),
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
    }
    out = REPO_ROOT / stage / "results" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, default=_to_json) + "\n")
    return out
