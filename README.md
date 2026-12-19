# AlloyLens — Materials Engineering Research Workbench

Interactive machine-learning workbench for alloy property screening, uncertainty-aware inverse design, coherent process comparison, ferritic creep rupture analysis, and guarded rotating-bending fatigue endurance estimation.

> **Research Screening Disclaimer:** AlloyLens is an empirical materials-research screening workbench. Outputs are NOT certified engineering allowables, safety inspections, maintenance schedules, or remaining useful life (RUL) guarantees.

---

## Project Architecture

- **`src/alloylens/`**: Deterministic ingestion adapters, chemistry/thermodynamic descriptors, Phase 2 primary steel models, Phase 3 split-conformal calibration + `SteelInferenceEngine`, Phase 4 `InverseAlloyDesigner` + `ProcessExplorer`, and Phase 5 `CreepInferenceEngine`, `CreepScenarioExplorer`, `FatigueInferenceEngine`, and `FatigueRouteConditionGuard`.
- **`artifacts/`**: SHA-256-verified primary (`registry.json`), durability (`durability_registry.json`), applicability-domain, and train-only fatigue guard artifacts.
- **`api/`**: FastAPI + Pydantic v2 backend serving 16 validated `/api/v1` endpoints, finite-JSON guarantees, quarantine enforcement, and HTML/CSV/JSON exports ([API Reference](docs/API_REFERENCE.md)).
- **`frontend/`**: React + TypeScript + Vite + Plotly desktop/mobile research workbench (`Overview`, `Property Lab`, `Design Studio`, `Process Explorer`, `Creep Life Lab`, `Fatigue Lab`, `Alloy Comparison`, `Data & Evidence`, and `EvidenceDrawer`).

---

## Quick Launch (Windows PowerShell)

### One-Command Launch

```powershell
.\launch_alloylens.ps1 -OpenBrowser
```

- **Dashboard:** `http://127.0.0.1:5173/`
- **Backend API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/api/v1/health`

### Manual Two-Terminal Launch

**Terminal 1 (FastAPI Backend):**
```powershell
$env:PYTHONPATH=".;src"
.\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (React Frontend):**
```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## Running Automated Tests & Production Build

```powershell
# Python ML, leakage, conformal calibration, design, durability, and FastAPI integration tests
$env:PYTHONPATH=".;src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Frontend unit tests & TypeScript / Vite build
Set-Location frontend
npm test
npm run build
```

---

## Documentation & Reports

- [Project Status](docs/PROJECT_STATUS.md)
- [Model Cards](docs/MODEL_CARDS.md)
- [API Reference](docs/API_REFERENCE.md)
- Phase Reports: [Data Audit](reports/data_audit.md), [Phase 1](reports/phase1_report.md), [Phase 2](reports/phase2_report.md), [Phase 3](reports/phase3_report.md), [Phase 4](reports/phase4_report.md), [Phase 5](reports/phase5_report.md), [Phase 6](reports/phase6_report.md)
