"""FastAPI application entrypoint for AlloyLens Research Workbench (Phase 6A)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from alloylens.config import FIGURES_DIR
from alloylens.design.inverse_design import INVERSE_DESIGN_DISCLAIMER, InverseDesignError
from alloylens.design.process_explorer import PROCESS_ASSOCIATION_DISCLAIMER
from alloylens.durability.creep_engine import CREEP_SCREENING_DISCLAIMER, CreepValidationError
from alloylens.durability.fatigue_engine import FATIGUE_DISCLAIMER, FatigueValidationError
from alloylens.durability.fatigue_guard import FatigueGuardError
from alloylens.inference.applicability import InputValidationError
from alloylens.inference.engine import SCREENING_DISCLAIMER
from api.sanitize import ensure_finite_json, sanitize_error_message
from api.schemas import (
    CreepExploreRequest,
    CreepPredictRequest,
    ExportRequest,
    FatigueCompareRequest,
    FatiguePredictRequest,
    SteelDesignRequest,
    SteelPredictRequest,
    SteelProcessExploreRequest,
)
from api.services import (
    build_dataset_summary,
    build_datasets_inventory,
    build_evidence_report,
    build_presets_response,
    build_schema_response,
    compare_fatigue_recipes,
    predict_fatigue_with_guard,
    render_export,
)
from api.state import WorkbenchState, load_workbench_state


def _get_state(request: Request) -> WorkbenchState:
    if not hasattr(request.app.state, "workbench") or request.app.state.workbench is None:
        request.app.state.workbench = load_workbench_state()
    return request.app.state.workbench


def create_app(initial_state: WorkbenchState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "workbench") or application.state.workbench is None:
            application.state.workbench = load_workbench_state()
        yield

    application = FastAPI(
        title="AlloyLens Materials Research Workbench API",
        version="1.0.0-phase6a",
        description=(
            "Thin API over validated Phase 1-5 steel mechanical property, inverse design, "
            "process comparison, creep rupture life, and fatigue strength engines. "
            "Research screening tool only; not certified structural engineering software."
        ),
        lifespan=lifespan,
    )
    if initial_state is not None:
        application.state.workbench = initial_state

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(RequestValidationError)
    async def pydantic_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = []
        for err in exc.errors():
            item = {k: v for k, v in err.items() if k != "ctx"}
            if "ctx" in err:
                item["ctx"] = {str(ck): str(cv) for ck, cv in err["ctx"].items()}
            safe_errors.append(ensure_finite_json(item))
        return JSONResponse(
            status_code=422,
            content={"error": "RequestValidationError", "detail": safe_errors},
        )

    @application.exception_handler(InputValidationError)
    @application.exception_handler(InverseDesignError)
    @application.exception_handler(CreepValidationError)
    @application.exception_handler(FatigueValidationError)
    @application.exception_handler(FatigueGuardError)
    async def domain_validation_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": type(exc).__name__, "detail": sanitize_error_message(str(exc))},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "InternalServerError", "detail": "Internal processing error."},
        )

    @application.get("/", include_in_schema=False)
    def root_index(request: Request) -> dict[str, Any]:
        st = _get_state(request)
        return {
            "service": "AlloyLens Materials Research Workbench API",
            "version": "1.0.0-phase6a",
            "status": "ok" if (st.steel_available and st.creep_available and st.fatigue_available) else "degraded",
            "docs_url": "/docs",
            "openapi_url": "/openapi.json",
            "health_url": "/api/v1/health",
            "note": "Phase 6A API backend running. React dashboard UI is implemented in Phases 6B-6F.",
        }

    router = APIRouter(prefix="/api/v1")

    @router.get("/health")
    def health(request: Request) -> dict[str, Any]:
        st = _get_state(request)
        steel_reg = st.steel_engine.registry if st.steel_engine else None
        creep_meta = st.creep_engine.metadata if st.creep_engine else None
        fat_meta = st.fatigue_f1.metadata if st.fatigue_f1 else None
        return ensure_finite_json(
            {
                "status": "ok" if (st.steel_available and st.creep_available and st.fatigue_available) else "degraded",
                "api_version": "1.0.0-phase6a",
                "engines": {
                    "steel": {
                        "available": st.steel_available,
                        "engine_id": steel_reg["engine_id"] if steel_reg else None,
                        "version": steel_reg["registry_version"] if steel_reg else None,
                        "dataset_sha256_prefix": steel_reg["dataset_clean_sha256"][:12] if steel_reg else None,
                        "error": st.steel_error,
                    },
                    "creep": {
                        "available": st.creep_available,
                        "model_id": creep_meta["model_id"] if creep_meta else None,
                        "version": creep_meta["model_version"] if creep_meta else None,
                        "dataset_sha256_prefix": creep_meta["dataset_clean_sha256"][:12] if creep_meta else None,
                        "error": st.creep_error,
                    },
                    "fatigue": {
                        "available": st.fatigue_available,
                        "model_ids": ["fatigue_F1_process_design_v1", "fatigue_F2_enhanced_inclusions_v1"] if st.fatigue_available else [],
                        "version": fat_meta["model_version"] if fat_meta else None,
                        "guard_version": st.fatigue_guard.state["guard_version"] if st.fatigue_guard else None,
                        "error": st.fatigue_error,
                    },
                },
                "screening_notice": "Research screening tool only; not certified material qualification.",
            }
        )

    @router.get("/schema/{engine}")
    def get_schema(engine: str, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        try:
            return build_schema_response(st, engine)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=sanitize_error_message(str(exc))) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=sanitize_error_message(str(exc))) from exc

    @router.get("/presets/{engine}")
    def get_presets(engine: str, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        try:
            return build_presets_response(st, engine)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=sanitize_error_message(str(exc))) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=sanitize_error_message(str(exc))) from exc

    @router.get("/steel/routes")
    def get_steel_routes(request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.steel_available:
            raise HTTPException(status_code=503, detail=st.steel_error or "Steel engine unavailable")
        return ensure_finite_json(
            {
                "count": len(st.steel_routes),
                "blocked_clusters": [11],
                "routes": st.steel_routes,
                "note": "Coherent observed non-Cluster-11 processing routes (train_count >= 5).",
            }
        )

    @router.post("/steel/predict")
    def steel_predict(req: SteelPredictRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.steel_available or st.steel_engine is None:
            raise HTTPException(status_code=503, detail=st.steel_error or "Steel engine unavailable")
        payload = req.model_dump()
        explain = bool(payload.pop("explain", True))
        res = st.steel_engine.predict(payload, explain=explain)
        reg = st.steel_engine.registry
        return ensure_finite_json(
            {
                **res,
                "engine": "primary_steel_engine",
                "model_version": reg["registry_version"],
                "inputs": payload,
                "units": {"composition": "wt.%", "ys_mpa": "MPa", "uts_mpa": "MPa", "ductility_pct": "%"},
                "outputs": res["predictions"],
                "interval_policy": {
                    "method": reg["calibration"]["selected_method"],
                    "nominal_coverage": reg["calibration"]["nominal_coverage"],
                    "note": "Nominal 90% group-weighted split-conformal intervals; not simultaneous across all targets and not guaranteed under distribution shift.",
                },
                "limitations": [
                    "Cluster 11 blocked due to only 2 connected chemistry groups.",
                    "Feature explanations reflect statistical model association, not causation.",
                ],
            }
        )

    @router.post("/steel/design")
    def steel_design(req: SteelDesignRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.steel_available or st.designer is None or st.steel_engine is None:
            raise HTTPException(status_code=503, detail=st.steel_error or "Steel design engine unavailable")
        res = st.designer.search(req.model_dump())
        return ensure_finite_json(
            {
                **res,
                "engine": "inverse_alloy_designer",
                "model_version": st.steel_engine.registry["registry_version"],
                "inputs": req.model_dump(),
                "units": {"composition": "wt.%", "ys_mpa": "MPa", "uts_mpa": "MPa", "ductility_pct": "%"},
                "interval_policy": {
                    "method": st.steel_engine.registry["calibration"]["selected_method"],
                    "nominal_coverage": st.steel_engine.registry["calibration"]["nominal_coverage"],
                    "note": "Marginal per-target 90% conformal bounds; interval screening never shrinks bounds.",
                },
                "limitations": [
                    "Hypothetical compositions lack experimental synthesis and testing verification.",
                    INVERSE_DESIGN_DISCLAIMER,
                ],
            }
        )

    @router.post("/steel/process-explore")
    def steel_process_explore(req: SteelProcessExploreRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.steel_available or st.process_explorer is None or st.steel_engine is None:
            raise HTTPException(status_code=503, detail=st.steel_error or "Process explorer unavailable")
        res = st.process_explorer.explore(
            composition_wt_pct=req.composition_wt_pct,
            include_low_support=req.include_low_support,
            objectives=req.objectives,
        )
        return ensure_finite_json(
            {
                **res,
                "engine": "process_explorer",
                "model_version": st.steel_engine.registry["registry_version"],
                "inputs": req.model_dump(),
                "units": {"composition": "wt.%", "ys_mpa": "MPa", "uts_mpa": "MPa", "ductility_pct": "%"},
                "disclaimer": PROCESS_ASSOCIATION_DISCLAIMER,
                "limitations": [
                    "No arbitrary heat-treatment flag combinations or unverified continuous temperatures.",
                    "Observed associations only, not causal metallurgical effects.",
                ],
            }
        )

    @router.post("/creep/predict")
    def creep_predict(req: CreepPredictRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.creep_available or st.creep_engine is None:
            raise HTTPException(status_code=503, detail=st.creep_error or "Creep engine unavailable")
        payload = req.model_dump()
        res = st.creep_engine.predict(payload)
        meta = st.creep_engine.metadata
        return ensure_finite_json(
            {
                **res,
                "engine": "creep_rupture_v1",
                "inputs": payload,
                "units": {
                    "composition": "wt.%",
                    "rupture_stress_mpa": "MPa (applied uniaxial stress, NOT pressure)",
                    "temperature_k": "K",
                    "estimated_rupture_hours": "hours",
                },
                "outputs": res["prediction"],
                "interval_policy": {
                    "method": meta["calibration"]["selected_method"],
                    "nominal_coverage": meta["calibration"]["nominal_coverage"],
                    "half_width_log10": meta["calibration"]["selected_half_width_log10"],
                    "multiplicative_factor": meta["calibration"]["selected_multiplicative_factor"],
                    "note": "Interval is symmetric in log10(h) and multiplicative [pred/13.018, pred*13.018] in hours.",
                },
                "provenance": {
                    "dataset_id": meta["dataset_id"],
                    "dataset_clean_sha256": meta["dataset_clean_sha256"],
                    "split_manifest_sha256": meta["split_manifest_sha256"],
                },
                "limitations": meta["limitations"],
                "disclaimer": CREEP_SCREENING_DISCLAIMER,
            }
        )

    @router.post("/creep/explore")
    def creep_explore(req: CreepExploreRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.creep_available or st.creep_explorer is None or st.creep_engine is None:
            raise HTTPException(status_code=503, detail=st.creep_error or "Creep scenario explorer unavailable")
        temp_grid_k = req.temp_grid_k
        if temp_grid_k is None and req.temp_grid_c is not None:
            temp_grid_k = [float(tc) + 273.15 for tc in req.temp_grid_c]
        res = st.creep_explorer.explore(
            base_state=req.base_state.model_dump(),
            stress_grid_mpa=req.stress_grid_mpa,
            temp_grid_k=temp_grid_k,
        )
        meta = st.creep_engine.metadata
        return ensure_finite_json(
            {
                **res,
                "engine": "creep_scenario_explorer",
                "model_version": meta["model_version"],
                "inputs": req.model_dump(),
                "units": {"rupture_stress_mpa": "MPa", "temperature_k": "K", "temperature_c": "C", "estimated_rupture_hours": "hours"},
                "limitations": meta["limitations"] + [
                    "Unsupported curve points return null values (gaps) and must not be connected across unsupported gaps.",
                    "Constant uniaxial test conditions only; not RUL, wear, or safe service years.",
                ],
            }
        )

    @router.post("/fatigue/predict")
    def fatigue_predict(req: FatiguePredictRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.fatigue_available:
            raise HTTPException(status_code=503, detail=st.fatigue_error or "Fatigue engine unavailable")
        payload = req.model_dump()
        feature_set = payload.pop("feature_set")
        res = predict_fatigue_with_guard(st, payload, feature_set=feature_set)
        return ensure_finite_json(
            {
                **res,
                "engine": f"fatigue_{feature_set}",
                "inputs": req.model_dump(),
                "units": {"composition": "wt.%", "fatigue_strength_mpa": "MPa (rotating-bending at 10^7 cycles)"},
                "outputs": res["prediction"],
                "limitations": [
                    "Rotating-bending endurance threshold at 10^7 cycles only (not S-N cycle life).",
                    "Carburized steels (has_carburizing=1) carry limited calibration/test group coverage.",
                ],
            }
        )

    @router.post("/fatigue/compare")
    def fatigue_compare(req: FatigueCompareRequest, request: Request) -> dict[str, Any]:
        st = _get_state(request)
        if not st.fatigue_available:
            raise HTTPException(status_code=503, detail=st.fatigue_error or "Fatigue engine unavailable")
        return compare_fatigue_recipes(
            st,
            composition_wt_pct=req.composition_wt_pct,
            red_ratio=req.RedRatio,
            recipe_ids=req.recipe_ids,
            dA=req.dA,
            dB=req.dB,
            dC=req.dC,
            feature_set=req.feature_set,
        )

    @router.get("/evidence/figures/{figure_name}")
    def get_evidence_figure(figure_name: str) -> Response:
        # Strict basename allowlist preventing path traversal
        if "/" in figure_name or "\\" in figure_name or ".." in figure_name or not figure_name.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid figure filename.")
        fig_path = (FIGURES_DIR / figure_name).resolve()
        if fig_path.parent != FIGURES_DIR.resolve() or not fig_path.exists():
            raise HTTPException(status_code=404, detail=f"Figure '{figure_name}' not found.")
        return FileResponse(path=fig_path, media_type="image/png")

    @router.get("/evidence/{report}")
    def get_evidence(report: str) -> dict[str, Any]:
        try:
            return build_evidence_report(report)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=sanitize_error_message(str(exc))) from exc

    @router.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        return build_datasets_inventory()

    @router.get("/datasets/{dataset_id}/summary")
    def get_dataset_summary_route(
        dataset_id: str,
        split: str | None = Query(default=None),
        subfamily: str | None = Query(default=None),
        cluster_id: int | None = Query(default=None, ge=0, le=11),
        limit: int = Query(default=15, ge=1, le=25),
    ) -> dict[str, Any]:
        try:
            return build_dataset_summary(
                dataset_id=dataset_id,
                split=split,
                subfamily=subfamily,
                cluster_id=cluster_id,
                limit=limit,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=sanitize_error_message(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=sanitize_error_message(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=sanitize_error_message(str(exc))) from exc

    @router.post("/export")
    def export_report(req: ExportRequest) -> Response:
        content, media_type, filename = render_export(req)
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    application.include_router(router)
    return application


app = create_app()
