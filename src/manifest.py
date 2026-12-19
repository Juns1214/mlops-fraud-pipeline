"""Run manifest: one JSON file that records exactly what produced the evidence.

Written as the last pipeline stage. It lets a reviewer check that a rerun used
the same data (SHA-256), the same configuration (params.yaml hash), the same
code (git commit) and the same package versions.
"""
from __future__ import annotations

import platform
import re
import sys
from datetime import datetime, timezone
from importlib import metadata

import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR, ROOT, load_params, read_json, sha256_of, write_json
from src.tracking import git_commit


def pinned_requirements(path=ROOT / "requirements.txt") -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if m:
            pins[m.group(1)] = m.group(2)
    return pins


def installed_versions(names) -> dict[str, dict]:
    out = {}
    for name, pinned in names.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        out[name] = {"pinned": pinned, "installed": installed, "match": installed == pinned}
    return out


def build_manifest() -> dict:
    params = load_params()
    raw = ROOT / params["data"]["raw_path"]
    labels = pd.read_csv(raw, usecols=["Class"])["Class"]
    deps = installed_versions(pinned_requirements())
    champion = read_json(MODELS_DIR / "champion_meta.json") if (MODELS_DIR / "champion_meta.json").exists() else {}
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data": {
            "path": params["data"]["raw_path"],
            "sha256": sha256_of(raw),
            "matches_expected_kaggle_file": sha256_of(raw) == params["data"]["expected_sha256"],
            "rows": int(len(labels)),
            "frauds": int(labels.sum()),
        },
        "params_sha256": sha256_of(ROOT / "params.yaml"),
        "dvc_lock_sha256": sha256_of(ROOT / "dvc.lock") if (ROOT / "dvc.lock").exists() else None,
        "champion": {k: champion.get(k) for k in ("model_family", "version", "run_id", "operating_threshold")},
        "dependencies": deps,
        "all_dependencies_match_pins": all(d["match"] for d in deps.values()),
    }


def main() -> int:
    m = build_manifest()
    write_json(REPORTS_DIR / "run_manifest.json", m)
    print(f"Manifest: commit {m['git_commit']}, data sha256 {m['data']['sha256'][:12]}..., "
          f"dependencies match pins: {m['all_dependencies_match_pins']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
