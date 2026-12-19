"""Versioned local model registry with SHA-256 integrity verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from alloylens.config import ROOT_DIR
from alloylens.ingestion.provenance import sha256_file
from alloylens.inference.applicability import ApplicabilityDomain

DEFAULT_REGISTRY_PATH = ROOT_DIR / "artifacts" / "registry.json"


def save_registry(registry_data: dict[str, Any], path: Path = DEFAULT_REGISTRY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry_data, indent=2), encoding="utf-8")
    return path


def load_registry_bundle(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load registry JSON, verify artifact SHA-256 hashes, and return models + applicability."""
    if not registry_path.exists():
        raise FileNotFoundError(f"Model registry not found at {registry_path}")

    reg = json.loads(registry_path.read_text(encoding="utf-8"))

    # Verify & load applicability domain artifact
    app_rel = reg["applicability"]["artifact_path"]
    app_path = ROOT_DIR / app_rel
    if sha256_file(app_path) != reg["applicability"]["artifact_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for applicability artifact: {app_path}")
    applicability = ApplicabilityDomain.from_dict(json.loads(app_path.read_text(encoding="utf-8")))

    # Verify & load fitted model pipelines
    models = {}
    for target, entry in reg["models"].items():
        m_path = ROOT_DIR / entry["artifact_path"]
        actual_sha = sha256_file(m_path)
        if actual_sha != entry["artifact_sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for model '{entry['model_id']}' at {m_path}: "
                f"expected {entry['artifact_sha256']}, got {actual_sha}"
            )
        models[target] = joblib.load(m_path)

    return {
        "registry": reg,
        "models": models,
        "applicability": applicability,
    }
