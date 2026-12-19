"""Creep rupture feature whitelists, descriptors, and Larson-Miller physics-guided models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from alloylens.config import CREEP_ELEMENTS

CREEP_HT_NUMERIC_COLS = [
    "norm_temp_k",
    "norm_time_h",
    "temper_temp_k",
    "temper_time_h",
    "anneal_temp_k",
    "anneal_time_h",
]

CREEP_HT_CAT_COLS = [
    "norm_cooling_code",
    "temper_cooling_code",
    "anneal_cooling_code",
]

CREEP_BINARY_COLS = ["is_annealed"]
CREEP_LOADING_COLS = ["rupture_stress_mpa", "temperature_k"]

CREEP_DESCRIPTOR_COLS = [
    "log10_stress",
    "inv_temp_1000_k",
    "hollomon_jaffe_temper_proxy",
    "cr_mo_w_eq",
    "mx_precip_formers",
    "total_alloying_wt_pct",
]

CREEP_FORBIDDEN_COLS = {
    "record_id",
    "source_dataset",
    "source_row_id",
    "group_id",
    "steel_subfamily",
    "is_core_subfamily",
    "is_replicate_condition",
    "temperature_c",
    "split",
    "lifetime_h",
    "log10_lifetime_h",
}


class CreepFeatureSelector(BaseEstimator, TransformerMixin):
    """Select strictly whitelisted creep inputs and compute deterministic descriptors."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CreepFeatureSelector":
        self.numeric_cols_ = (
            list(CREEP_ELEMENTS)
            + list(CREEP_HT_NUMERIC_COLS)
            + list(CREEP_LOADING_COLS)
            + list(CREEP_DESCRIPTOR_COLS)
        )
        self.binary_cols_ = list(CREEP_BINARY_COLS)
        self.categorical_cols_ = list(CREEP_HT_CAT_COLS)
        self.output_cols_ = self.numeric_cols_ + self.binary_cols_ + self.categorical_cols_
        if set(self.output_cols_) & CREEP_FORBIDDEN_COLS:
            raise ValueError("Leakage guard blocked forbidden creep column!")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in CREEP_ELEMENTS + CREEP_HT_NUMERIC_COLS + CREEP_LOADING_COLS:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in self.binary_cols_:
            out[c] = X[c].astype(int)
        for c in self.categorical_cols_:
            # Preserve missing anneal_cooling_code as explicit string token 'not_annealed'
            out[c] = X[c].apply(lambda v: "missing" if pd.isna(v) else str(int(float(v))))

        stress = np.maximum(out["rupture_stress_mpa"].to_numpy(dtype=float), 1e-6)
        temp_k = np.maximum(out["temperature_k"].to_numpy(dtype=float), 1.0)
        t_temp = np.maximum(out["temper_temp_k"].to_numpy(dtype=float), 1.0)
        t_time = np.maximum(out["temper_time_h"].to_numpy(dtype=float), 1e-6)

        out["log10_stress"] = np.log10(stress)
        out["inv_temp_1000_k"] = 1000.0 / temp_k
        out["hollomon_jaffe_temper_proxy"] = t_temp * (20.0 + np.log10(t_time)) / 1000.0
        out["cr_mo_w_eq"] = out["Cr"] + out["Mo"] + 0.5 * out["W"]
        out["mx_precip_formers"] = out["V"] + out["Nb"] + out["N"]
        out["total_alloying_wt_pct"] = out[CREEP_ELEMENTS].sum(axis=1)
        return out[self.output_cols_]


class LarsonMillerBaseline(BaseEstimator, RegressorMixin):
    """Physics-guided Larson-Miller baseline trained strictly on training data.

    Formulation: T * (log10(t_r) + C_LMP) = P_LMP(sigma, Cr_subfamily)
    => log10(t_r) = [a0 + a1*log10(sigma) + a2*(log10(sigma))^2 + b*Cr_eq] / (T/1000) - C_LMP
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def _design_matrix(self, X: pd.DataFrame) -> np.ndarray:
        temp_k = np.maximum(pd.to_numeric(X["temperature_k"], errors="coerce").to_numpy(dtype=float), 1.0)
        stress = np.maximum(pd.to_numeric(X["rupture_stress_mpa"], errors="coerce").to_numpy(dtype=float), 1e-6)
        log_s = np.log10(stress)
        cr = pd.to_numeric(X["Cr"], errors="coerce").to_numpy(dtype=float)
        mo = pd.to_numeric(X["Mo"], errors="coerce").to_numpy(dtype=float)
        w = pd.to_numeric(X["W"], errors="coerce").to_numpy(dtype=float)
        v_el = pd.to_numeric(X["V"], errors="coerce").to_numpy(dtype=float)
        nb = pd.to_numeric(X["Nb"], errors="coerce").to_numpy(dtype=float)

        inv_t = 1000.0 / temp_k
        return np.column_stack(
            [
                inv_t,
                inv_t * log_s,
                inv_t * (log_s**2),
                inv_t * cr,
                inv_t * (mo + 0.5 * w),
                inv_t * (v_el + nb),
            ]
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LarsonMillerBaseline":
        M = self._design_matrix(X)
        self.scaler_ = StandardScaler()
        self.reg_ = Ridge(alpha=self.alpha)
        self.reg_.fit(self.scaler_.fit_transform(M), np.asarray(y, dtype=float))
        self.c_lmp_estimate_ = float(-self.reg_.intercept_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        M = self._design_matrix(X)
        return self.reg_.predict(self.scaler_.transform(M))


class EmpiricalStressTempBaseline(BaseEstimator, RegressorMixin):
    """Simple empirical log-stress + inverse-temperature linear baseline."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def _design_matrix(self, X: pd.DataFrame) -> np.ndarray:
        temp_k = np.maximum(pd.to_numeric(X["temperature_k"], errors="coerce").to_numpy(dtype=float), 1.0)
        stress = np.maximum(pd.to_numeric(X["rupture_stress_mpa"], errors="coerce").to_numpy(dtype=float), 1e-6)
        return np.column_stack([np.log10(stress), 1000.0 / temp_k, stress, temp_k])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EmpiricalStressTempBaseline":
        M = self._design_matrix(X)
        self.scaler_ = StandardScaler()
        self.reg_ = Ridge(alpha=self.alpha)
        self.reg_.fit(self.scaler_.fit_transform(M), np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.reg_.predict(self.scaler_.transform(self._design_matrix(X)))


class LMPResidualHybridRegressor(BaseEstimator, RegressorMixin):
    """Physics-guided residual hybrid: LarsonMillerBaseline + ML residual regressor."""

    def __init__(self, residual_pipeline: Any, lmp_alpha: float = 1.0) -> None:
        self.residual_pipeline = residual_pipeline
        self.lmp_alpha = lmp_alpha

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LMPResidualHybridRegressor":
        y_arr = np.asarray(y, dtype=float)
        self.lmp_ = LarsonMillerBaseline(alpha=self.lmp_alpha).fit(X, y_arr)
        residuals = y_arr - self.lmp_.predict(X)
        self.resid_model_ = clone(self.residual_pipeline)
        self.resid_model_.fit(X, residuals)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.lmp_.predict(X) + self.resid_model_.predict(X)
