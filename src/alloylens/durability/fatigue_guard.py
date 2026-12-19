"""Train-only route and condition applicability guard for NIMS Fatigue models."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alloylens.config import FATIGUE_HT_COLS, FATIGUE_INCLUSION_COLS, PROCESSED_DIR, ROOT_DIR
from alloylens.durability.fatigue_engine import FATIGUE_STAGE_FLAGS

DURABILITY_DIR = ROOT_DIR / "artifacts" / "durability"
FATIGUE_GUARD_PATH = DURABILITY_DIR / "fatigue_route_guard.json"
FATIGUE_GUARD_VERSION = "1.0.0-phase6a"

STAGE_PARAM_MAP: dict[str, dict[str, Any]] = {
    "has_through_hardening": {
        "temps": ["THT"],
        "rates_or_other": ["THQCr"],
        "times": ["THt"],
        "inactive_zero_cols": ["THt", "THQCr"],
        "inactive_sentinel_cols": ["THT"],
    },
    "has_carburizing": {
        "temps": ["CT", "QmT"],
        "rates_or_other": [],
        "times": ["Ct"],
        "inactive_zero_cols": ["Ct"],
        "inactive_sentinel_cols": ["CT", "QmT"],
    },
    "has_diffusion": {
        "temps": ["DT"],
        "rates_or_other": [],
        "times": ["Dt"],
        "inactive_zero_cols": ["Dt"],
        "inactive_sentinel_cols": ["DT"],
    },
    "has_tempering": {
        "temps": ["TT"],
        "rates_or_other": ["TCr"],
        "times": ["Tt"],
        "inactive_zero_cols": ["Tt", "TCr"],
        "inactive_sentinel_cols": ["TT"],
    },
}


class FatigueGuardError(ValueError):
    """Raised when fatigue inputs violate route, stage, template, or F2 inclusion guards."""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_fatigue_route_guard(save: bool = True) -> dict[str, Any]:
    """Derive route/template bounds strictly from training rows of fatigue_clean.csv."""
    df = pd.read_csv(PROCESSED_DIR / "fatigue_clean.csv")
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)

    # Observed complete compatible heat-treatment recipes (excluding raw Sl. No.)
    group_cols = FATIGUE_STAGE_FLAGS
    recipes: list[dict[str, Any]] = []
    grouped = train_df.groupby(group_cols, as_index=False)

    for idx, (keys, sub) in enumerate(grouped):
        flags = {col: int(val) for col, val in zip(group_cols, keys)}
        param_bounds: dict[str, dict[str, float]] = {}
        active_cols: list[str] = []
        for flag, spec in STAGE_PARAM_MAP.items():
            if flags[flag] == 1:
                active_cols.extend(spec["temps"] + spec["rates_or_other"] + spec["times"])

        for col in active_cols + ["RedRatio"]:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            if len(vals) > 0:
                param_bounds[col] = {
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "median": float(vals.median()),
                }

        # Observed complete training parameter templates for each recipe (deduped HT + RedRatio)
        ht_key_cols = active_cols + ["RedRatio"]
        dedup_ht = sub[ht_key_cols].drop_duplicates().reset_index(drop=True)
        rep = sub.iloc[0]
        default_ht: dict[str, Any] = {}
        for col in FATIGUE_HT_COLS + ["RedRatio"]:
            v = rep[col]
            default_ht[col] = None if pd.isna(v) else float(v)

        warnings: list[str] = []
        if flags["has_carburizing"] == 1:
            warnings.append(
                "Limited-evidence stratum: carburized steels have sparse independent chemistry group coverage in calibration/test."
            )

        active_labels = [f.replace("has_", "").replace("_", " ") for f, v in flags.items() if v == 1]
        recipe_id = f"FAT_R{idx:02d}"
        recipes.append(
            {
                "recipe_id": recipe_id,
                "label": " + ".join(active_labels) if active_labels else "As-rolled / Untreated (no thermal stage)",
                "flags": flags,
                "train_row_count": int(len(sub)),
                "train_group_count": int(sub["group_id"].nunique()),
                "observed_unique_ht_templates": int(len(dedup_ht)),
                "active_param_columns": active_cols,
                "param_bounds": param_bounds,
                "default_ht_params": default_ht,
                "observed_ht_vectors": [
                    {c: (None if pd.isna(row[c]) else float(row[c])) for c in ht_key_cols}
                    for _, row in dedup_ht.iterrows()
                ],
                "limited_evidence": bool(flags["has_carburizing"] == 1 or int(sub["group_id"].nunique()) < 10),
                "warnings": warnings,
            }
        )

    inclusion_bounds = {
        col: {
            "min": float(train_df[col].dropna().min()),
            "max": float(train_df[col].dropna().max()),
        }
        for col in FATIGUE_INCLUSION_COLS
    }

    guard_payload = {
        "guard_id": "fatigue_route_condition_guard",
        "guard_version": FATIGUE_GUARD_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fitted_on": "fatigue_train_only",
        "train_rows": int(len(train_df)),
        "train_groups": int(train_df["group_id"].nunique()),
        "observed_recipes": recipes,
        "inclusion_bounds_f2": inclusion_bounds,
        "carburizing_warning": (
            "Limited-evidence warning: carburized steels (has_carburizing=1) represent a minority route stratum; "
            "treat predictions and intervals for carburized recipes with extra caution."
        ),
    }

    if save:
        DURABILITY_DIR.mkdir(parents=True, exist_ok=True)
        FATIGUE_GUARD_PATH.write_text(json.dumps(guard_payload, indent=2), encoding="utf-8")
        sha_path = DURABILITY_DIR / "fatigue_route_guard.sha256"
        sha_path.write_text(_file_sha256(FATIGUE_GUARD_PATH), encoding="utf-8")

    return guard_payload


class FatigueRouteConditionGuard:
    """Enforces train-observed route recipes, binary flags, active-stage rules, and F2 inclusion bounds."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.recipes_by_flags: dict[tuple[int, int, int, int], dict[str, Any]] = {
            tuple(int(r["flags"][f]) for f in FATIGUE_STAGE_FLAGS): r
            for r in state["observed_recipes"]
        }
        self.recipes_by_id: dict[str, dict[str, Any]] = {
            r["recipe_id"]: r for r in state["observed_recipes"]
        }

    @classmethod
    def from_file(cls, path: Path = FATIGUE_GUARD_PATH) -> "FatigueRouteConditionGuard":
        if not path.exists():
            raise FileNotFoundError(f"Fatigue guard artifact missing: {path}")
        sha_path = path.with_suffix(".sha256")
        if not sha_path.exists():
            raise FileNotFoundError(f"Fatigue guard checksum missing: {sha_path}")
        expected_sha = sha_path.read_text(encoding="utf-8").strip()
        actual_sha = _file_sha256(path)
        if actual_sha != expected_sha:
            raise ValueError("Fatigue route guard SHA-256 verification failed.")
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def _validate_binary_flag(self, payload: dict[str, Any], flag: str) -> int:
        if flag not in payload or payload[flag] is None:
            raise FatigueGuardError(f"Missing binary route stage flag '{flag}'.")
        raw = payload[flag]
        if isinstance(raw, bool):
            return int(raw)
        try:
            fval = float(raw)
        except (TypeError, ValueError) as exc:
            raise FatigueGuardError(f"Flag '{flag}' must be binary 0 or 1, got {raw!r}.") from exc
        if not np.isfinite(fval) or fval not in (0.0, 1.0):
            raise FatigueGuardError(f"Flag '{flag}' must be binary 0 or 1, got {raw!r}.")
        return int(fval)

    def assess_and_validate(
        self,
        payload: dict[str, Any],
        feature_set: str = "F1_process_design",
        require_exact_template: bool = True,
    ) -> dict[str, Any]:
        """Validate stage flags, active-stage parameters, observed recipe support, and F2 inclusions."""
        flags = {f: self._validate_binary_flag(payload, f) for f in FATIGUE_STAGE_FLAGS}
        key = tuple(flags[f] for f in FATIGUE_STAGE_FLAGS)

        # Reject missing active-stage parameters or contradictory parameters for inactive stages
        for flag, spec in STAGE_PARAM_MAP.items():
            is_active = flags[flag] == 1
            if is_active:
                for col in spec["temps"] + spec["rates_or_other"] + spec["times"]:
                    val = payload.get(col)
                    if val is None or pd.isna(val):
                        raise FatigueGuardError(
                            f"Active stage '{flag}=1' requires finite numeric parameter '{col}'."
                        )
                    fval = float(val)
                    if not np.isfinite(fval) or fval <= 0:
                        raise FatigueGuardError(
                            f"Active stage '{flag}=1' requires positive finite '{col}', got {val!r}."
                        )
            else:
                # Reject contradictory non-placeholder active inputs when stage is disabled
                for col in spec["temps"]:
                    val = payload.get(col)
                    if val is not None and not pd.isna(val):
                        fval = float(val)
                        if not np.isfinite(fval):
                            raise FatigueGuardError(f"Non-finite '{col}'={val!r}.")
                        if abs(fval - 30.0) > 1e-6:
                            raise FatigueGuardError(
                                f"Contradictory input: '{flag}=0' (inactive) cannot specify '{col}={fval}' (expected null or 30 C sentinel)."
                            )
                for col in spec["inactive_zero_cols"]:
                    val = payload.get(col)
                    if val is not None and not pd.isna(val):
                        fval = float(val)
                        if not np.isfinite(fval) or abs(fval) > 1e-6:
                            raise FatigueGuardError(
                                f"Contradictory input: '{flag}=0' (inactive) cannot specify non-zero '{col}={fval}'."
                            )

        # Reduction ratio must be finite positive
        rr_raw = payload.get("RedRatio")
        if rr_raw is None or pd.isna(rr_raw) or not np.isfinite(float(rr_raw)) or float(rr_raw) <= 0:
            raise FatigueGuardError("Missing or non-positive finite 'RedRatio'.")

        # Check F2 validated inclusion inputs strictly
        if feature_set == "F2_enhanced_inclusions":
            inc_bounds = self.state["inclusion_bounds_f2"]
            for col in FATIGUE_INCLUSION_COLS:
                val = payload.get(col)
                if val is None or pd.isna(val):
                    raise FatigueGuardError(
                        f"Feature set F2 requires validated measured inclusion input '{col}' (use F1 when inclusions are unmeasured)."
                    )
                fval = float(val)
                if not np.isfinite(fval) or fval < 0.0:
                    raise FatigueGuardError(f"Inclusion '{col}' must be finite >= 0, got {val!r}.")

        recipe = self.recipes_by_flags.get(key)
        if recipe is None:
            return {
                "route_supported": False,
                "route_status": "unsupported",
                "recipe_id": None,
                "recipe_label": "Unobserved stage combination",
                "limited_evidence": True,
                "reasons": [
                    f"Heat-treatment stage combination {flags} was never observed in fatigue training data."
                ],
                "warnings": ["Arbitrary unobserved heat-treatment stage combinations are blocked."],
            }

        reasons: list[str] = []
        warnings = list(recipe["warnings"])
        status = "supported"

        # Check numeric bounds of active HT parameters & RedRatio against observed training recipe
        param_bounds = recipe["param_bounds"]
        for col, bnd in param_bounds.items():
            fval = float(payload[col])
            if fval < bnd["min"] - 1e-6 or fval > bnd["max"] + 1e-6:
                reasons.append(
                    f"Parameter '{col}={fval}' outside observed training recipe '{recipe['recipe_id']}' range [{bnd['min']}, {bnd['max']}]."
                )
                status = "unsupported"

        # Optionally verify parameter vector lies close to an observed complete training HT template
        if status == "supported" and require_exact_template:
            active_ht = recipe["active_param_columns"] + ["RedRatio"]
            q_vec = np.array([float(payload[c]) for c in active_ht], dtype=float)
            obs_mat = np.array([[float(t[c]) for c in active_ht] for t in recipe["observed_ht_vectors"]], dtype=float)
            spans = np.maximum(obs_mat.max(axis=0) - obs_mat.min(axis=0), 1.0)
            min_norm_dist = float(np.abs((obs_mat - q_vec[None, :]) / spans[None, :]).max(axis=1).min())
            if min_norm_dist > 0.25:
                reasons.append(
                    f"Heat-treatment parameter combination lies away from observed training templates for '{recipe['recipe_id']}' (normalized dist={min_norm_dist:.2f} > 0.25)."
                )
                status = "unsupported"

        if feature_set == "F2_enhanced_inclusions":
            for col, bnd in self.state["inclusion_bounds_f2"].items():
                fval = float(payload[col])
                if fval > bnd["max"] + 1e-6:
                    reasons.append(
                        f"Inclusion '{col}={fval}' exceeds training max ({bnd['max']})."
                    )
                    status = "low_support" if status == "supported" else status

        if status == "supported":
            reasons.append(
                f"Matches observed fatigue training recipe '{recipe['recipe_id']}' ({recipe['label']}, train_rows={recipe['train_row_count']})."
            )

        return {
            "route_supported": status != "unsupported",
            "route_status": status,
            "recipe_id": recipe["recipe_id"],
            "recipe_label": recipe["label"],
            "limited_evidence": bool(recipe["limited_evidence"]),
            "reasons": reasons,
            "warnings": warnings,
        }
