"""Documented materials-science descriptors and strict feature whitelists for Phase 2.

All descriptors are deterministic functions of the 18 elemental weight percentages (wt.%).
No target variables, IDs, or held-out statistics are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from alloylens.config import BIRBILIS_ELEMENTS

# IUPAC standard atomic weights (g/mol)
ATOMIC_MASS_G_MOL = {
    "Al": 26.9815,
    "Cu": 63.546,
    "Mn": 54.9380,
    "N": 14.0067,
    "Ni": 58.6934,
    "Ti": 47.867,
    "S": 32.06,
    "Fe": 55.845,
    "Zr": 91.224,
    "P": 30.9738,
    "Si": 28.085,
    "V": 50.9415,
    "Mo": 95.95,
    "Co": 58.9332,
    "C": 12.011,
    "Nb": 92.9064,
    "B": 10.81,
    "Cr": 51.9961,
}

# Standard empirical/metallic radii (pm) used in Magpie/HEA literature
ATOMIC_RADIUS_PM = {
    "Al": 143.0,
    "Cu": 128.0,
    "Mn": 127.0,
    "N": 75.0,
    "Ni": 124.0,
    "Ti": 147.0,
    "S": 104.0,
    "Fe": 126.0,
    "Zr": 160.0,
    "P": 110.0,
    "Si": 117.0,
    "V": 134.0,
    "Mo": 139.0,
    "Co": 125.0,
    "C": 77.0,
    "Nb": 146.0,
    "B": 87.0,
    "Cr": 128.0,
}

# Pauling electronegativity (dimensionless)
PAULING_EN = {
    "Al": 1.61,
    "Cu": 1.90,
    "Mn": 1.55,
    "N": 3.04,
    "Ni": 1.91,
    "Ti": 1.54,
    "S": 2.58,
    "Fe": 1.83,
    "Zr": 1.33,
    "P": 2.19,
    "Si": 1.90,
    "V": 1.63,
    "Mo": 2.16,
    "Co": 1.88,
    "C": 2.55,
    "Nb": 1.60,
    "B": 2.04,
    "Cr": 1.66,
}

# Valence Electron Concentration (total valence electrons: s+p for main group, s+d for transition metals)
VALENCE_ELECTRONS = {
    "Al": 3.0,
    "Cu": 11.0,
    "Mn": 7.0,
    "N": 5.0,
    "Ni": 10.0,
    "Ti": 4.0,
    "S": 6.0,
    "Fe": 8.0,
    "Zr": 4.0,
    "P": 5.0,
    "Si": 4.0,
    "V": 5.0,
    "Mo": 6.0,
    "Co": 9.0,
    "C": 4.0,
    "Nb": 5.0,
    "B": 3.0,
    "Cr": 6.0,
}

ROUTE_BINARY_COLS = [
    "route_carburized",
    "route_mock_or_pseudo_carburized",
    "route_normalized",
    "route_annealed",
    "route_quenched",
    "route_tempered",
    "route_cold_worked",
    "route_hot_rolled",
    "route_grade_spec_only",
]

PROCESSING_CATEGORICAL_COLS = [
    "cluster_id",
    "quench_medium",
    "cooling_mode",
]

DESCRIPTOR_COLS = [
    "mean_atomic_mass_amu",
    "mean_atomic_radius_pm",
    "std_atomic_radius_pm",
    "mean_electronegativity",
    "std_electronegativity",
    "mean_vec",
    "mixing_entropy_r",
    "ce_iiw_wt_pct",
    "pcm_ito_bessyo_wt_pct",
    "total_alloying_wt_pct",
    "interstitial_cn_wt_pct",
    "carbide_formers_wt_pct",
    "ni_eq_schaeffler",
    "cr_eq_schaeffler",
]

FORBIDDEN_LEAKAGE_COLS = {
    "record_id",
    "source_dataset",
    "primary_source_entry",
    "source_entry_ids",
    "duplicate_merge_count",
    "group_id",
    "grade_name_raw",
    "grade_name_norm",
    "processing_condition_raw",
    "cluster_label_raw",
    "cluster_display_name",
    "cluster_insufficient_coverage",
    "comp_sum_wt_pct",
    "split",
    "ys_mpa",
    "uts_mpa",
    "ductility_pct",
}

DESCRIPTOR_DOCS = {
    "mean_atomic_mass_amu": "Atomic-fraction weighted mean atomic mass sum(x_i * M_i) [amu], converting wt.% via M_i.",
    "mean_atomic_radius_pm": "Atomic-fraction weighted mean empirical radius sum(x_i * r_i) [pm].",
    "std_atomic_radius_pm": "Atomic-fraction weighted radius spread sqrt(sum(x_i * (r_i - r_bar)^2)) [pm].",
    "mean_electronegativity": "Atomic-fraction weighted Pauling electronegativity sum(x_i * chi_i) [dimensionless].",
    "std_electronegativity": "Atomic-fraction weighted electronegativity spread sqrt(sum(x_i * (chi_i - chi_bar)^2)).",
    "mean_vec": "Atomic-fraction weighted valence electron concentration sum(x_i * VEC_i) [e/atom].",
    "mixing_entropy_r": "Ideal configurational entropy -sum(x_i * ln(x_i)) [units of gas constant R].",
    "ce_iiw_wt_pct": "IIW Carbon Equivalent: C + Mn/6 + (Cr+Mo+V)/5 + (Ni+Cu)/15 [wt.% eq.; standard for C/low-alloy steels].",
    "pcm_ito_bessyo_wt_pct": "Ito-Bessyo weldability parameter Pcm: C + Si/30 + (Mn+Cu+Cr)/20 + Ni/60 + Mo/15 + V/10 + 5*B [wt.% eq.].",
    "total_alloying_wt_pct": "Total non-Fe alloying content 100 - Fe [wt.%].",
    "interstitial_cn_wt_pct": "Interstitial solute content C + N [wt.%].",
    "carbide_formers_wt_pct": "Strong carbide/nitride formers Cr + Mo + V + Nb + Ti [wt.%].",
    "ni_eq_schaeffler": "Austenite stabilizer equivalent Ni + 30*C + 0.5*Mn [wt.% eq., Schaeffler-type].",
    "cr_eq_schaeffler": "Ferrite stabilizer equivalent Cr + Mo + 1.5*Si + 0.5*Nb [wt.% eq., Schaeffler-type].",
}


def compute_steel_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute documented physics/metallurgical descriptors from 18 wt.% element columns."""
    w = df[BIRBILIS_ELEMENTS].to_numpy(dtype=float)
    masses = np.array([ATOMIC_MASS_G_MOL[el] for el in BIRBILIS_ELEMENTS], dtype=float)
    radii = np.array([ATOMIC_RADIUS_PM[el] for el in BIRBILIS_ELEMENTS], dtype=float)
    ens = np.array([PAULING_EN[el] for el in BIRBILIS_ELEMENTS], dtype=float)
    vecs = np.array([VALENCE_ELECTRONS[el] for el in BIRBILIS_ELEMENTS], dtype=float)

    moles = w / masses[None, :]
    mole_sum = np.maximum(moles.sum(axis=1, keepdims=True), 1e-12)
    x = moles / mole_sum  # atomic fractions summing to 1

    mean_mass = (x * masses[None, :]).sum(axis=1)
    mean_r = (x * radii[None, :]).sum(axis=1)
    std_r = np.sqrt(((x * (radii[None, :] - mean_r[:, None]) ** 2)).sum(axis=1))
    mean_en = (x * ens[None, :]).sum(axis=1)
    std_en = np.sqrt(((x * (ens[None, :] - mean_en[:, None]) ** 2)).sum(axis=1))
    mean_vec = (x * vecs[None, :]).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(x > 0, -x * np.log(x), 0.0)
    s_mix = terms.sum(axis=1)

    c = df["C"].to_numpy(dtype=float)
    mn = df["Mn"].to_numpy(dtype=float)
    si = df["Si"].to_numpy(dtype=float)
    cr = df["Cr"].to_numpy(dtype=float)
    mo = df["Mo"].to_numpy(dtype=float)
    v = df["V"].to_numpy(dtype=float)
    ni = df["Ni"].to_numpy(dtype=float)
    cu = df["Cu"].to_numpy(dtype=float)
    b = df["B"].to_numpy(dtype=float)
    fe = df["Fe"].to_numpy(dtype=float)
    n_el = df["N"].to_numpy(dtype=float)
    nb = df["Nb"].to_numpy(dtype=float)
    ti = df["Ti"].to_numpy(dtype=float)

    ce_iiw = c + mn / 6.0 + (cr + mo + v) / 5.0 + (ni + cu) / 15.0
    pcm = c + si / 30.0 + (mn + cu + cr) / 20.0 + ni / 60.0 + mo / 15.0 + v / 10.0 + 5.0 * b
    total_alloy = 100.0 - fe
    interstitial_cn = c + n_el
    carbide_formers = cr + mo + v + nb + ti
    ni_eq = ni + 30.0 * c + 0.5 * mn
    cr_eq = cr + mo + 1.5 * si + 0.5 * nb

    return pd.DataFrame(
        {
            "mean_atomic_mass_amu": mean_mass,
            "mean_atomic_radius_pm": mean_r,
            "std_atomic_radius_pm": std_r,
            "mean_electronegativity": mean_en,
            "std_electronegativity": std_en,
            "mean_vec": mean_vec,
            "mixing_entropy_r": s_mix,
            "ce_iiw_wt_pct": ce_iiw,
            "pcm_ito_bessyo_wt_pct": pcm,
            "total_alloying_wt_pct": total_alloy,
            "interstitial_cn_wt_pct": interstitial_cn,
            "carbide_formers_wt_pct": carbide_formers,
            "ni_eq_schaeffler": ni_eq,
            "cr_eq_schaeffler": cr_eq,
        },
        index=df.index,
    )


def get_feature_whitelist(feature_set: str) -> dict[str, list[str]]:
    """Return strictly whitelisted numeric, binary, and categorical columns for E1/E2/E3."""
    if feature_set == "E1":
        return {"numeric": list(BIRBILIS_ELEMENTS), "binary": [], "categorical": []}
    if feature_set == "E2":
        return {
            "numeric": list(BIRBILIS_ELEMENTS),
            "binary": list(ROUTE_BINARY_COLS),
            "categorical": list(PROCESSING_CATEGORICAL_COLS),
        }
    if feature_set == "E3":
        return {
            "numeric": list(BIRBILIS_ELEMENTS) + list(DESCRIPTOR_COLS),
            "binary": list(ROUTE_BINARY_COLS),
            "categorical": list(PROCESSING_CATEGORICAL_COLS),
        }
    raise ValueError(f"Unknown feature_set: {feature_set!r}")


class SteelFeatureSelector(BaseEstimator, TransformerMixin):
    """Select whitelisted features and append deterministic descriptors for E3.

    Guarantees no forbidden ID, group, split, or target columns enter the pipeline.
    """

    def __init__(self, feature_set: str = "E2") -> None:
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SteelFeatureSelector":
        spec = get_feature_whitelist(self.feature_set)
        self.numeric_cols_ = spec["numeric"]
        self.binary_cols_ = spec["binary"]
        self.categorical_cols_ = spec["categorical"]
        self.output_cols_ = self.numeric_cols_ + self.binary_cols_ + self.categorical_cols_
        for c in self.output_cols_:
            if c in FORBIDDEN_LEAKAGE_COLS:
                raise ValueError(f"Leakage guard blocked forbidden column {c!r}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for el in BIRBILIS_ELEMENTS:
            out[el] = X[el].astype(float)
        if self.feature_set == "E3":
            desc = compute_steel_descriptors(X)
            for c in DESCRIPTOR_COLS:
                out[c] = desc[c].astype(float)
        for c in self.binary_cols_:
            out[c] = X[c].astype(int)
        for c in self.categorical_cols_:
            out[c] = X[c].astype(str) if c != "cluster_id" else X[c].astype(int)
        return out[self.output_cols_]
