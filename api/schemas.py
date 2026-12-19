"""Strict Pydantic v2 request models and finite validation for AlloyLens API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _check_finite_number(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("Numeric values must be finite (NaN/Infinity are rejected).")
    return f


def _check_finite_float_dict(d: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value for '{k}'.")
        out[str(k)] = fv
    return out


class SteelPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Al: float = 0.0
    Cu: float = 0.0
    Mn: float = 0.0
    N: float = 0.0
    Ni: float = 0.0
    Ti: float = 0.0
    S: float = 0.0
    Fe: float
    Zr: float = 0.0
    P: float = 0.0
    Si: float = 0.0
    V: float = 0.0
    Mo: float = 0.0
    Co: float = 0.0
    C: float = 0.0
    Nb: float = 0.0
    B: float = 0.0
    Cr: float = 0.0

    cluster_id: int
    quench_medium: str = "unspecified_quench"
    cooling_mode: str = "unspecified"
    route_carburized: int = 0
    route_mock_or_pseudo_carburized: int = 0
    route_normalized: int = 0
    route_annealed: int = 0
    route_quenched: int = 0
    route_tempered: int = 0
    route_cold_worked: int = 0
    route_hot_rolled: int = 0
    route_grade_spec_only: int = 0
    explain: bool = True

    @model_validator(mode="after")
    def validate_all_finite(self) -> "SteelPredictRequest":
        for name, val in self.model_dump().items():
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Field '{name}' must be finite.")
        return self


class SteelDesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ys_min: float | None = Field(default=None, ge=0.0)
    ys_max: float | None = Field(default=None, ge=0.0)
    uts_min: float | None = Field(default=None, ge=0.0)
    uts_max: float | None = Field(default=None, ge=0.0)
    ductility_min: float | None = Field(default=None, ge=0.0)
    ductility_max: float | None = Field(default=None, ge=0.0)

    locked_elements: dict[str, float] = Field(default_factory=dict)
    element_bounds: dict[str, list[float]] = Field(default_factory=dict)
    allowed_clusters: list[int] | None = None
    allowed_route_ids: list[str] | None = None
    budget: int = Field(default=200, ge=20, le=500)
    top_k: int = Field(default=10, ge=1, le=50)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    include_low_support: bool = False
    objectives: tuple[str, str] = ("uts_mpa", "ductility_pct")

    @field_validator("locked_elements")
    @classmethod
    def check_locked_finite(cls, v: dict[str, float]) -> dict[str, float]:
        return _check_finite_float_dict(v)

    @field_validator("element_bounds")
    @classmethod
    def check_bounds_finite(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        for el, pair in v.items():
            if len(pair) != 2 or not (math.isfinite(pair[0]) and math.isfinite(pair[1])):
                raise ValueError(f"element_bounds['{el}'] must be [min, max] with finite values.")
        return v


class SteelProcessExploreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    composition_wt_pct: dict[str, float]
    include_low_support: bool = True
    objectives: tuple[str, str] = ("uts_mpa", "ductility_pct")

    @field_validator("composition_wt_pct")
    @classmethod
    def check_comp_finite(cls, v: dict[str, float]) -> dict[str, float]:
        return _check_finite_float_dict(v)


class CreepPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    C: float = 0.0
    Si: float = 0.0
    Mn: float = 0.0
    P: float = 0.0
    S: float = 0.0
    Cr: float = 0.0
    Mo: float = 0.0
    W: float = 0.0
    Ni: float = 0.0
    Cu: float = 0.0
    V: float = 0.0
    Nb: float = 0.0
    N: float = 0.0
    Al: float = 0.0
    B: float = 0.0
    Co: float = 0.0
    Ta: float = 0.0
    O: float = 0.0
    Re: float = 0.0

    rupture_stress_mpa: float
    temperature_k: float | None = None
    temperature_c: float | None = None
    norm_temp_k: float
    norm_time_h: float
    norm_cooling_code: int
    temper_temp_k: float
    temper_time_h: float
    temper_cooling_code: int
    is_annealed: int = 0
    anneal_temp_k: float | None = None
    anneal_time_h: float | None = None
    anneal_cooling_code: int | None = None

    @model_validator(mode="after")
    def check_finite(self) -> "CreepPredictRequest":
        for name, val in self.model_dump().items():
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Field '{name}' must be finite.")
        return self


class CreepExploreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_state: CreepPredictRequest
    stress_grid_mpa: list[float] | None = Field(default=None, min_length=2, max_length=25)
    temp_grid_k: list[float] | None = Field(default=None, min_length=2, max_length=25)
    temp_grid_c: list[float] | None = Field(default=None, min_length=2, max_length=25)

    @model_validator(mode="after")
    def validate_grids(self) -> "CreepExploreRequest":
        if self.temp_grid_k is not None and self.temp_grid_c is not None:
            raise ValueError("Provide either temp_grid_k or temp_grid_c, not both.")
        for name, grid in [("stress_grid_mpa", self.stress_grid_mpa), ("temp_grid_k", self.temp_grid_k), ("temp_grid_c", self.temp_grid_c)]:
            if grid is not None:
                for x in grid:
                    if not math.isfinite(x):
                        raise ValueError(f"Non-finite value in {name}.")
                if name == "stress_grid_mpa" and any(x <= 0 for x in grid):
                    raise ValueError("All stress_grid_mpa values must be > 0 MPa.")
                if name == "temp_grid_k" and any(x <= 273.15 for x in grid):
                    raise ValueError("All temp_grid_k values must be > 273.15 K.")
                if name == "temp_grid_c" and any(x <= 0 for x in grid):
                    raise ValueError("All temp_grid_c values must be > 0 C.")
        return self


class FatiguePredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    C: float = 0.0
    Si: float = 0.0
    Mn: float = 0.0
    P: float = 0.0
    S: float = 0.0
    Ni: float = 0.0
    Cr: float = 0.0
    Cu: float = 0.0
    Mo: float = 0.0

    RedRatio: float
    NT: float | None = None
    THT: float | None = None
    THt: float | None = None
    THQCr: float | None = None
    CT: float | None = None
    Ct: float | None = None
    DT: float | None = None
    Dt: float | None = None
    QmT: float | None = None
    TT: float | None = None
    Tt: float | None = None
    TCr: float | None = None

    has_through_hardening: int
    has_carburizing: int
    has_diffusion: int
    has_tempering: int

    dA: float | None = None
    dB: float | None = None
    dC: float | None = None

    feature_set: Literal["F1_process_design", "F2_enhanced_inclusions"] = "F1_process_design"

    @model_validator(mode="after")
    def check_finite(self) -> "FatiguePredictRequest":
        for name, val in self.model_dump().items():
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Field '{name}' must be finite.")
        return self


class FatigueCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    composition_wt_pct: dict[str, float]
    RedRatio: float | None = Field(default=None, gt=0.0)
    recipe_ids: list[str] | None = Field(default=None, max_length=10)
    dA: float | None = Field(default=None, ge=0.0)
    dB: float | None = Field(default=None, ge=0.0)
    dC: float | None = Field(default=None, ge=0.0)
    feature_set: Literal["F1_process_design", "F2_enhanced_inclusions"] = "F1_process_design"

    @field_validator("composition_wt_pct")
    @classmethod
    def check_comp(cls, v: dict[str, float]) -> dict[str, float]:
        return _check_finite_float_dict(v)


class ExportItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str
    engine: str
    model_version: str
    status: str
    provenance: str = "model_estimate"
    inputs: dict[str, Any] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    disclaimer: str = ""


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["json", "csv", "html"] = "json"
    report_title: str = Field(default="AlloyLens Workbench Session Export", max_length=120)
    items: list[ExportItem] = Field(min_length=1, max_length=25)
