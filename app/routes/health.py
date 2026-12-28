"""Root and health-check endpoints."""

from fastapi import APIRouter, Depends, Response, status

from app.config import Settings
from app.dependencies import get_app_settings, get_audit_service, get_model_service
from app.schemas import HealthComponent, HealthResponse, RootResponse
from app.services.audit_service import AuditService
from app.services.model_service import ModelService

router = APIRouter(tags=["System"])


@router.get("/", response_model=RootResponse, summary="API metadata")
def root(settings: Settings = Depends(get_app_settings)) -> RootResponse:
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        status="running",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )


@router.get("/health", response_model=HealthResponse, summary="Application and artifact health check")
def health(
    response: Response,
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    audit_service: AuditService = Depends(get_audit_service),
) -> HealthResponse:
    model_ok = model_service.is_available
    audit_ok = audit_service.is_available

    if model_ok and audit_ok:
        overall = "healthy"
    elif model_ok and not audit_ok:
        overall = "degraded"
    else:
        overall = "unhealthy"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        version=settings.app_version,
        model=HealthComponent(
            available=model_ok,
            status="available" if model_ok else "unavailable",
            path=model_service.model_path.name,
            reason=None if model_ok else model_service.load_error,
        ),
        audit_engine=HealthComponent(
            available=audit_ok,
            status="available" if audit_ok else "unavailable",
            path=audit_service.audit_path.name,
            reason=None if audit_ok else audit_service.unavailable_reason,
        ),
    )
