"""Project paths, schemas, and deterministic constants for AlloyLens."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "Datasets"
DATA_DIR = ROOT_DIR / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"
SPLITS_DIR = MANIFESTS_DIR / "splits"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42

RAW_FILES = {
    "birbilis_steel_2025": (
        DATASETS_DIR
        / "A database of mechanical properties of steels"
        / "A database of mechanical properties of steels"
        / "Steel database with labelled clusters.xlsx"
    ),
    "cambridge_creep_taka": DATASETS_DIR / "creeprupt" / "taka",
    "cambridge_creep_doc": DATASETS_DIR / "creeprupt" / "creeprupt.txt",
    "nims_fatigue_data": DATASETS_DIR / "archive (3)" / "data.csv",
    "matminer_steel_strength": DATASETS_DIR / "archive (1)" / "steel_strength.csv",
    "alloys_csv": DATASETS_DIR / "archive (2)" / "Alloys.csv",
    "borg_hea_2020": DATASETS_DIR / "archive (4)" / "High Entropy Alloy Properties.csv",
}

BIRBILIS_ELEMENTS = [
    "Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr",
    "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr",
]

BIRBILIS_CLUSTER_DISPLAY_NAMES = {
    0: "C00: Carburized (pseudocarburized) - oil quenched - tempered",
    1: "C01: Hot rolled / structural grade specification",
    2: "C02: Quenched (oil) / general-purpose tested steel",
    3: "C03: Normalized / annealed cold-drawn bar stock",
    4: "C04: Normalized (air cooled) - general-purpose steel",
    5: "C05: Carburized (direct/pot quenched) - tempered",
    6: "C06: Quenched (oil) & tempered - high-strength structural",
    7: "C07: Annealed (furnace cooled) - round stock",
    8: "C08: Carburized (mock carburized/reheated) - oil quenched - tempered",
    9: "C09: Normalized - round normalized stock",
    10: "C10: Quenched (water) & tempered - high-strength structural",
    11: "C11: Plate - as-rolled/grade spec [INSUFFICIENT COVERAGE: 2 GROUPS]",
}

CREEP_RAW_COLUMNS = [
    "lifetime_h",
    "rupture_stress_mpa",
    "temperature_k",
    "C", "Si", "Mn", "P", "S", "Cr", "Mo", "W", "Ni", "Cu",
    "V", "Nb", "N", "Al", "B", "Co", "Ta", "O",
    "norm_temp_k", "norm_time_h", "norm_cooling_code",
    "temper_temp_k", "temper_time_h", "temper_cooling_code",
    "anneal_temp_k", "anneal_time_h", "anneal_cooling_code",
    "Re",
]

CREEP_ELEMENTS = [
    "C", "Si", "Mn", "P", "S", "Cr", "Mo", "W", "Ni", "Cu",
    "V", "Nb", "N", "Al", "B", "Co", "Ta", "O", "Re",
]

FATIGUE_ELEMENTS = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]
FATIGUE_HT_COLS = ["NT", "THT", "THt", "THQCr", "CT", "Ct", "DT", "Dt", "QmT", "TT", "Tt", "TCr"]
FATIGUE_INCLUSION_COLS = ["dA", "dB", "dC"]

MATMINER_ELEMENTS = ["c", "mn", "si", "cr", "ni", "mo", "v", "n", "nb", "co", "w", "al", "ti"]
