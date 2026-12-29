"""FastAPI application entrypoint for the DWEX Dewatering Estimation System."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import validate_runtime_settings
from app.core.database import init_db
from app.core.storage import get_or_create_default_dwex_stamp_path
from app.domains.estimations.router import router as estimations_router
from app.domains.level_verification.router import router as level_verification_router
from app.domains.sheet_export.router import router as sheet_export_router


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Validate runtime settings and initialize DB schema and default DWEX stamp asset."""
    validate_runtime_settings()
    init_db()
    get_or_create_default_dwex_stamp_path()
    yield


settings = validate_runtime_settings()


app = FastAPI(
    title="DWEX Dewatering Estimator API",
    description=(
        "Internal Geotechnical & Estimation Engineering Platform for DWEX "
        "(Dewatering & Specialized Equipment Experts, Dubai, UAE)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(estimations_router)
app.include_router(level_verification_router)
app.include_router(sheet_export_router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Return service liveness metadata."""
    return {"status": "ok", "service": "dwex-dewatering-estimator"}
