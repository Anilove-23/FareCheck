"""Single-trip fare prediction endpoint."""

import anyio
from fastapi import APIRouter, Depends

from app.dependencies import get_audit_service, require_model_available, verify_api_key
from app.schemas import PredictionData, PredictionResponse, TripRequest
from app.services.audit_service import AuditService
from app.services.model_service import ModelService
from app.services.preprocessing import prepare_single_trip
from app.utils.logger import get_logger

logger = get_logger("routes.predict")
router = APIRouter(prefix="/api/v1", tags=["Prediction"], dependencies=[Depends(verify_api_key)])


def _run_prediction(
    payload: TripRequest,
    model_service: ModelService,
    audit_service: AuditService,
) -> PredictionData:
    X, duration_seconds = prepare_single_trip(payload.model_dump(), model_service.feature_names)
    predicted_fare = model_service.predict_single(X, audit_limits=audit_service.limits)
    return PredictionData(
        predicted_fare=round(predicted_fare, 2),
        currency="USD",
        duration_seconds=round(duration_seconds, 2),
        distance_miles=float(payload.distance),
    )


@router.post("/predict", response_model=PredictionResponse, summary="Predict base taxi fare")
async def predict_fare(
    payload: TripRequest,
    model_service: ModelService = Depends(require_model_available),
    audit_service: AuditService = Depends(get_audit_service),
) -> PredictionResponse:
    result = await anyio.to_thread.run_sync(_run_prediction, payload, model_service, audit_service)
    logger.info(
        "Prediction completed",
        extra={"duration_seconds": result.duration_seconds, "distance_miles": result.distance_miles},
    )
    return PredictionResponse(success=True, data=result)
