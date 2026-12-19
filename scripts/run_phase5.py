"""Phase 5 orchestrator: run Creep Life Engine, Fatigue Resistance Engine, and build durability registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from alloylens.durability.creep_engine import run_creep_pipeline
from alloylens.durability.fatigue_engine import run_fatigue_pipeline
from alloylens.durability.registry import DURABILITY_REGISTRY_PATH


def run_phase5() -> None:
    print("Running Phase 5A: Creep Rupture Life Engine...", flush=True)
    creep_sum = run_creep_pipeline()

    print("Running Phase 5B: Fatigue Resistance Engine...", flush=True)
    fatigue_sum = run_fatigue_pipeline()

    registry = {
        "registry_version": "1.0.0-phase5",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "creep_engine": creep_sum["metadata"],
        "fatigue_engine": {
            "dataset_id": fatigue_sum["dataset_id"],
            "dataset_clean_sha256": fatigue_sum["dataset_clean_sha256"],
            "split_manifest_sha256": fatigue_sum["split_manifest_sha256"],
            "target_verified_definition": fatigue_sum["target_verified_definition"],
            "applicability_path": fatigue_sum["applicability_path"],
            "applicability_sha256": fatigue_sum["applicability_sha256"],
            "models": fatigue_sum["models"],
            "disclaimer": fatigue_sum["disclaimer"],
        },
    }
    DURABILITY_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DURABILITY_REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    print("\nPhase 5 complete.")
    ct = creep_sum["test_overall"]
    cc = creep_sum["test_conformal_coverage"]["group_weighted"]
    print(
        f"  Creep ({creep_sum['metadata']['model_family']}): "
        f"Test log10_MAE={ct['log10_mae']}, log10_RMSE={ct['log10_rmse']}, R2={ct['log10_r2']}, "
        f"MedMult={ct['median_multiplicative_error_factor']}x, within 3x={ct['pct_within_factor_3']}%, "
        f"90% GW cov={cc['row_coverage']*100:.1f}% (factor={cc['multiplicative_factor']}x)"
    )
    for fs in ("F1_process_design", "F2_enhanced_inclusions"):
        fm = fatigue_sum["models"][fs]["test_metrics"]
        print(
            f"  Fatigue ({fs} | {fatigue_sum['models'][fs]['model_family']}): "
            f"Test MAE={fm['mae_mpa']} MPa, RMSE={fm['rmse_mpa']} MPa, R2={fm['r2']}, "
            f"90% GW cov={fm['group_weighted_row_coverage']*100:.1f}%"
        )


if __name__ == "__main__":
    run_phase5()
