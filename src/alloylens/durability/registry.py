"""Trusted durability model registry loader with SHA-256 verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from alloylens.config import ROOT_DIR
from alloylens.durability.creep_engine import CreepApplicabilityDomain, CreepInferenceEngine
from alloylens.durability.fatigue_engine import FatigueApplicabilityDomain, FatigueInferenceEngine
from alloylens.ingestion.provenance import sha256_file

DURABILITY_REGISTRY_PATH = ROOT_DIR / "artifacts" / "durability_registry.json"


def load_creep_engine(registry_path: Path = DURABILITY_REGISTRY_PATH) -> CreepInferenceEngine:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = reg["creep_engine"]
    m_path = ROOT_DIR / entry["artifact_path"]
    if sha256_file(m_path) != entry["artifact_sha256"]:
        raise RuntimeError("SHA-256 mismatch on creep_rupture_v1 artifact!")
    a_path = ROOT_DIR / entry["applicability_path"]
    if sha256_file(a_path) != entry["applicability_sha256"]:
        raise RuntimeError("SHA-256 mismatch on creep applicability artifact!")
    model = joblib.load(m_path)
    app = CreepApplicabilityDomain.from_dict(json.loads(a_path.read_text(encoding="utf-8")))
    return CreepInferenceEngine(model=model, applicability=app, metadata=entry)


def load_fatigue_engine(
    feature_set: str = "F1_process_design",
    registry_path: Path = DURABILITY_REGISTRY_PATH,
) -> FatigueInferenceEngine:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    fat_reg = reg["fatigue_engine"]
    entry = fat_reg["models"][feature_set]
    m_path = ROOT_DIR / entry["artifact_path"]
    if sha256_file(m_path) != entry["artifact_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on fatigue {feature_set} artifact!")
    a_path = ROOT_DIR / fat_reg["applicability_path"]
    if sha256_file(a_path) != fat_reg["applicability_sha256"]:
        raise RuntimeError("SHA-256 mismatch on fatigue applicability artifact!")
    model = joblib.load(m_path)
    app = FatigueApplicabilityDomain.from_dict(json.loads(a_path.read_text(encoding="utf-8")))
    return FatigueInferenceEngine(model=model, applicability=app, metadata=entry)
