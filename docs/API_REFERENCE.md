# AlloyLens Phase 6A — REST API Reference (`/api/v1`)

**Server Module:** [api/main.py](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/api/main.py)  
**Interactive OpenAPI Docs:** `GET /docs` and `GET /openapi.json` (generated automatically by FastAPI)  
**Launch Command (Windows PowerShell):**

```powershell
$env:PYTHONPATH=".;src"
.\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
```

All numeric outputs enforce strict finite JSON compliance (`NaN` and `Infinity` are rejected on input or mapped to explicit `null`). Predictions represent empirical research screening only, not certified structural qualification or Remaining Useful Life (RUL).

---

## Endpoints

| Method & Path | Purpose | Error / Guard Behavior |
|---|---|---|
| `GET /api/v1/health` | Startup integrity status, model IDs/versions, truncated SHA-256 prefixes (no local paths) | Returns `status="degraded"` if any registry fails SHA-256 check |
| `GET /api/v1/schema/{engine}` | Required inputs, units, cluster/cooling codes, train bounds, guard recipes (`steel`, `creep`, `fatigue`) | `404` unknown engine, `503` if engine unavailable |
| `GET /api/v1/presets/{engine}` | Observed training presets (`observed_training_reference`) with full valid payloads | `404` unknown engine, `503` if unavailable |
| `GET /api/v1/steel/routes` | `37` coherent observed non-Cluster-11 training routes (`train_count >= 5`) | Excludes blocked Cluster 11 |
| `POST /api/v1/steel/predict` | Validated `ys_mpa`, `uts_mpa`, `ductility_pct` predictions, 90% PIs, local explanations, nearest refs | `422` invalid/contradictory inputs; `200 blocked_unsupported` (no PI) for Cluster 11 / OOD |
| `POST /api/v1/steel/design` | Constrained inverse alloy design (`budget` in `20..500`, `seed` reproducible, Fe balance) | `422` impossible constraints, Cluster 11 only, or budget `> 500`; separates interval vs nominal vs near-miss |
| `POST /api/v1/steel/process-explore` | Same-chemistry evaluation across coherent observed routes (`train_count >= 5`) + Pareto trade-offs | `422` invalid chemistry; association disclaimer included |
| `POST /api/v1/creep/predict` | Uniaxial creep rupture screening (`hours` from `log10_lifetime_h`, `±1.1145` log10 / `13.018x` PI) | `422` mutually inconsistent `temperature_k`/`temperature_c`, fractional cooling code, conflicting `is_annealed=0`; `200 blocked_unsupported` for `other_Cr_transitional` / OOD |
| `POST /api/v1/creep/explore` | Stress-life and temperature-life curves for fixed chemistry/processing + trend check | Unsupported curve points return `estimated_rupture_hours=null` (`is_gap=true`) so unsupported points never connect |
| `POST /api/v1/fatigue/predict` | Gated $10^7$-cycle rotating-bending strength (MPa); `F1_process_design` default, `F2_enhanced_inclusions` gated | Enforces [fatigue_route_guard.json](file:///e:/Noooo!/RVCE/Subject%20El,%20PBL/sem%203/mat%20sci/artifacts/durability/fatigue_route_guard.json): `422` on non-binary flags, contradictory inactive stage values, or missing F2 inclusions (`dA/dB/dC`); flags `limited_evidence=true` on carburized `FAT_R01` |
| `POST /api/v1/fatigue/compare` | Fixed-chemistry comparison across observed training recipes (`FAT_R00`, `FAT_R01`, `FAT_R02`) | Explicitly marks limited-evidence strata (`has_carburizing=1`) |
| `GET /api/v1/datasets` | Dataset manifest, raw vs clean counts, quarantine & redistribution policy | `alloys_csv` marked `quarantined=true` |
| `GET /api/v1/datasets/{id}/summary` | Bounded aggregate histograms, missingness, distributions, capped reference sample (`limit <= 25`) | `403` on quarantined `alloys_csv` / deferred `borg_hea_2020`; no bulk export |
| `GET /api/v1/evidence/{report}` | Phase 1–5 evaluation summaries (`index`, `phase2`, `phase3`, `phase4`, `phase5_creep`, `phase5_fatigue`, `splits`, `model_cards`) | Plus `GET /api/v1/evidence/figures/{png}` with strict basename allowlist |
| `POST /api/v1/export` | Downloadable `json`, `csv`, or print-friendly `html` session export of selected user inputs/outputs | Contains user-selected results, units, versions, and disclaimers only |

---

## Example Requests

### `POST /api/v1/steel/predict`
```json
{
  "Al": 0.0, "Cu": 0.0, "Mn": 0.85, "N": 0.0, "Ni": 0.0, "Ti": 0.0,
  "S": 0.02, "Fe": 97.68, "Zr": 0.0, "P": 0.02, "Si": 0.25, "V": 0.0,
  "Mo": 0.20, "Co": 0.0, "C": 0.40, "Nb": 0.0, "B": 0.0, "Cr": 0.98,
  "cluster_id": 6,
  "quench_medium": "oil",
  "cooling_mode": "oil",
  "route_carburized": 0, "route_mock_or_pseudo_carburized": 0,
  "route_normalized": 1, "route_annealed": 0, "route_quenched": 1,
  "route_tempered": 1, "route_cold_worked": 0, "route_hot_rolled": 0,
  "route_grade_spec_only": 0,
  "explain": true
}
```

### `POST /api/v1/steel/design`
```json
{
  "ys_min": 350.0,
  "uts_min": 500.0,
  "ductility_min": 10.0,
  "locked_elements": {"Cr": 1.0, "Mo": 0.2},
  "budget": 120,
  "top_k": 10,
  "seed": 42
}
```

### `POST /api/v1/creep/explore`
```json
{
  "base_state": {
    "C": 0.1, "Si": 0.3, "Mn": 0.5, "P": 0.01, "S": 0.005, "Cr": 9.0, "Mo": 1.0,
    "W": 0.0, "Ni": 0.2, "Cu": 0.05, "V": 0.2, "Nb": 0.07, "N": 0.04,
    "Al": 0.01, "B": 0.0, "Co": 0.0, "Ta": 0.0, "O": 0.0, "Re": 0.0,
    "rupture_stress_mpa": 150.0, "temperature_k": 873.15,
    "norm_temp_k": 1323.0, "norm_time_h": 1.0, "norm_cooling_code": 1,
    "temper_temp_k": 1033.0, "temper_time_h": 1.0, "temper_cooling_code": 1,
    "is_annealed": 0
  },
  "stress_grid_mpa": [80.0, 120.0, 160.0, 200.0, 250.0],
  "temp_grid_c": [550.0, 600.0, 625.0, 650.0]
}
```
