"""Startup registry loader and dependency state for AlloyLens API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from alloylens.config import PROCESSED_DIR
from alloylens.design.inverse_design import InverseAlloyDesigner
from alloylens.design.process_explorer import ProcessExplorer
from alloylens.design.routes import get_observed_training_routes
from alloylens.durability.creep_engine import CreepInferenceEngine, CreepScenarioExplorer
from alloylens.durability.fatigue_engine import FatigueInferenceEngine
from alloylens.durability.fatigue_guard import FATIGUE_GUARD_PATH, FatigueRouteConditionGuard
from alloylens.durability.registry import (
    DURABILITY_REGISTRY_PATH,
    load_creep_engine,
    load_fatigue_engine,
)
from alloylens.inference.engine import SteelInferenceEngine
from alloylens.inference.registry import DEFAULT_REGISTRY_PATH
from api.sanitize import sanitize_error_message


@dataclass
class WorkbenchState:
    steel_available: bool = False
    steel_error: str | None = None
    steel_engine: SteelInferenceEngine | None = None
    steel_train_df: pd.DataFrame | None = None
    steel_routes: list[dict[str, Any]] = field(default_factory=list)
    designer: InverseAlloyDesigner | None = None
    process_explorer: ProcessExplorer | None = None

    creep_available: bool = False
    creep_error: str | None = None
    creep_engine: CreepInferenceEngine | None = None
    creep_explorer: CreepScenarioExplorer | None = None
    creep_train_df: pd.DataFrame | None = None

    fatigue_available: bool = False
    fatigue_error: str | None = None
    fatigue_f1: FatigueInferenceEngine | None = None
    fatigue_f2: FatigueInferenceEngine | None = None
    fatigue_guard: FatigueRouteConditionGuard | None = None
    fatigue_train_df: pd.DataFrame | None = None


def load_workbench_state(
    primary_registry_path: Path = DEFAULT_REGISTRY_PATH,
    durability_registry_path: Path = DURABILITY_REGISTRY_PATH,
    fatigue_guard_path: Path = FATIGUE_GUARD_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> WorkbenchState:
    """Load all trusted model artifacts once at startup with SHA-256 verification."""
    state = WorkbenchState()

    # 1. Primary Steel Engine + Design + Process Explorer
    try:
        steel_engine = SteelInferenceEngine.from_registry(primary_registry_path)
        steel_df = pd.read_csv(processed_dir / "steel_primary_clean.csv")
        steel_train = steel_df[steel_df["split"] == "train"].copy().reset_index(drop=True)
        routes = get_observed_training_routes(steel_train, min_count=5)
        state.steel_engine = steel_engine
        state.steel_train_df = steel_train
        state.steel_routes = routes
        state.designer = InverseAlloyDesigner(steel_engine, steel_train, routes)
        state.process_explorer = ProcessExplorer(steel_engine, steel_train, routes)
        state.steel_available = True
    except Exception as exc:
        state.steel_available = False
        state.steel_error = sanitize_error_message(f"Primary steel engine unavailable: {exc}")

    # 2. Creep Rupture Life Engine
    try:
        creep_engine = load_creep_engine(durability_registry_path)
        creep_df = pd.read_csv(processed_dir / "creep_clean.csv")
        state.creep_engine = creep_engine
        state.creep_explorer = CreepScenarioExplorer(creep_engine)
        state.creep_train_df = creep_df[creep_df["split"] == "train"].copy().reset_index(drop=True)
        state.creep_available = True
    except Exception as exc:
        state.creep_available = False
        state.creep_error = sanitize_error_message(f"Creep rupture engine unavailable: {exc}")

    # 3. Fatigue Resistance Engine + Train-Only Route Guard
    try:
        guard = FatigueRouteConditionGuard.from_file(fatigue_guard_path)
        f1 = load_fatigue_engine("F1_process_design", durability_registry_path)
        f2 = load_fatigue_engine("F2_enhanced_inclusions", durability_registry_path)
        fat_df = pd.read_csv(processed_dir / "fatigue_clean.csv")
        state.fatigue_guard = guard
        state.fatigue_f1 = f1
        state.fatigue_f2 = f2
        state.fatigue_train_df = fat_df[fat_df["split"] == "train"].copy().reset_index(drop=True)
        state.fatigue_available = True
    except Exception as exc:
        state.fatigue_available = False
        state.fatigue_error = sanitize_error_message(f"Fatigue engine unavailable: {exc}")

    return state
