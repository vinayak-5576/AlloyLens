# AlloyLens — Launch & 5–7 Minute Faculty Demonstration Guide

**Last Updated:** 2026-12-18  
**Runtime Mode:** 100% offline-capable local execution (local Vite bundle, no external CDN fonts, frozen local ML/conformal artifacts).

---

## 1. Prerequisites & Clean Windows Launch

1. **Prerequisites (already configured in repository):**
   - Python `.venv` (`.\.venv\Scripts\python.exe`, verified packages: `fastapi`, `uvicorn`, `pandas`, `numpy`, `scikit-learn`, `xgboost`).
   - Node.js + installed frontend packages inside `frontend\node_modules`.
   - Frozen registries in `artifacts\registry.json`, `artifacts\durability_registry.json`, and `artifacts\durability\fatigue_route_guard.json`.

2. **Preflight Environment & Port Check (Optional):**
   ```powershell
   .\launch_alloylens.ps1 -CheckOnly
   ```
   Verifies `.venv`, required ML libraries, frozen registries, `frontend\node_modules`, and ensures ports `8000` (FastAPI) and `5173` (Vite) are free (exits cleanly with owning PID if occupied).

3. **Start Workbench (`-OpenBrowser` opens `http://127.0.0.1:5173/` once both services report ready):**
   ```powershell
   .\launch_alloylens.ps1 -OpenBrowser
   ```
   Wait for:
   - `[OK] Python .venv, ML dependencies, frozen registries, ... verified.`
   - `Dashboard : http://127.0.0.1:5173/`
   - `Engines   : steel=1.0.0-phase3, creep=1.0.0-phase5, fatigue=1.0.0-phase6a`

4. **Stop Services:** Press `Ctrl+C` in the launcher PowerShell terminal (automatically stops uvicorn and Vite processes).

5. **Troubleshooting:**
   - *Port `8000` or `5173` occupied:* Inspect owning PID shown in the error (`Stop-Process -Id <PID> -Force`) and re-run `.\launch_alloylens.ps1`.
   - *Automated non-interactive readiness check:* Run `.\launch_alloylens.ps1 -SmokeTest` (starts both, polls `/api/v1/health` and Vite `200`, prints engine versions, and exits cleanly).

---

## 2. Live Faculty Demonstration Script (5–7 Minutes)

> **Key Framing Note:** Present AlloyLens consistently as an **uncertainty-aware engineering screening workbench**, never as a replacement for tensile/creep/fatigue testing or certified qualification.

### Minute 0:00 – 1:00 | Architecture, Provenance & Guardrails (`Overview`)
- Point out the top persistent banner (`Research screening tool — not certified material qualification`), verified registry pill (`Steel / Creep / Fatigue Ready`), and isolated domain navigation (`Primary Steel` vs `Creep Rupture` vs `Fatigue Resistance`).
- Highlight the **1,942** unique clean Birbilis steel rows deduplicated from **3,234** raw rows (with `1` physical `YS > UTS` violation quarantined and **212** connected grade-chemistry groups zero-overlapping across `1,400 / 268 / 274` train/cal/test).
- Note that `Alloys.csv` is visibly quarantined (`HTTP 403` if queried) rather than silently merged.

### Minute 1:00 – 2:15 | Calibrated Tensile Prediction & Safety Blocks (`Property Lab`)
- Show the loaded `AISI 4140 Steel (C06)` preset (`Supported`, nominal `YS` / `UTS` / `Ductility` with calibrated 90% group-weighted conformal intervals `[±289.5 MPa, ±237.6 MPa, ±8.61%]`).
- **Demonstrate Reproducibility Lock:** Change `C wt.%` (e.g., `0.26` → `0.50`). Show that the stale warning appears AND `Export HTML`, `Add to Comparison`, `Explore Routes`, and `Evidence Drawer` immediately lock (`disabled`) so an edited input can never be exported alongside an outdated prediction. Click **Run Prediction** to unlock.
- Open **Evidence Drawer** to show nearest experimental reference steels (`STEEL_*` + $L_\infty$ wt.% distances).
- Click **Test Blocked Cluster 11** → **Run Prediction** to show hard failure-mode blocking (`Cluster 11` has only 2 independent groups and 0 calibration groups, so reliable inference and intervals are blocked).

### Minute 2:15 – 3:30 | Uncertainty-Aware Inverse Alloy Design (`Design Studio` & `Process Explorer`)
- Show the initial **Moderate Exploratory (Q0)** result: **33** interval-screened candidates (top-K truncated to 12) vs **104** exclusively nominal-only matches (`137` total nominal). Explain *why* conformal interval screening rejects optimistic candidates whose upper/lower bounds fail strength/ductility bounds.
- Click **Extreme Feasibility Test (Q5)** → **Run Inverse Design Search** to show honest **0 feasible candidates** reporting exact shortfall diagnostics rather than relaxing intervals.
- Briefly switch to **Process Explorer** (`Recompute Route Matrix`) to show all **37** coherent observed processing routes (no arbitrary impossible flag mixing) evaluated for a fixed chemistry, then open one supported route back in `Property Lab`.

### Minute 3:30 – 5:00 | Physics-Guided Creep Rupture & Guarded Fatigue (`Creep Life Lab` & `Fatigue Lab`)
- In **Creep Life Lab**, toggle `°C` ↔ `K` (`600 °C` ↔ `873.15 K`), explain the **Larson–Miller residual hybrid** (`lmp_residual_hybrid_et`, test $\log_{10} R^2 = 0.8064$, median multiplicative factor `1.672×`, 90% PI factor `13.018×`) trained separately on Cambridge MAP failure-only ferritic steels (`2.25Cr` and `9–12Cr`).
- Point to blank gaps on the log-scale stress/temp trajectory curves where unsupported stresses are never interpolated across domain boundaries. Mention the side-by-side **Scenario A vs B** comparison and confirm `Test Blocked 5% Cr Subfamily` triggers domain abstention.
- In **Fatigue Lab**, show `F1` (Process + Chemistry) vs `F2` (+ Inclusions), switch to a carburized observed recipe (`FAT_R01`) to highlight the **Limited-Evidence Stratum** warning, and note that raw free-form treatment flags are blocked server-side (`FatigueRouteConditionGuard`).

### Minute 5:00 – 6:30 | Domain-Isolated Comparison & Honest Negative Evidence (`Alloy Comparison` & `Data & Evidence`)
- Open **Alloy Comparison**: switch tabs (`Primary Steel`, `Creep Rupture`, `Fatigue Resistance`) to demonstrate strict **cross-domain isolation** (creep hours and tensile MPa are never plotted on the same axis), show composition delta vs. baseline and JSON/CSV/HTML export.
- Open **Data & Evidence**: click `alloys_csv` to verify the live `403 Forbidden` quarantine enforcement, then view the **Model Evidence & Benchmarks** tab showing `E1 -> E2 -> E3` ablation gains, distant-chemistry OOD error degradation (`>0.25 wt.%` $L_\infty$), retrospective inverse-design P@5 vs random, and `Creep`/`Fatigue` evaluation plots.
