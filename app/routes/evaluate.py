"""Model evaluation endpoint accepting labeled CSV datasets."""

import anyio
from fastapi import APIRouter, Depends, File, UploadFile

from app.config import Settings
from app.dependencies import (
    get_app_settings,
    read_uploaded_csv,
    require_model_available,
    verify_api_key,
)
from app.schemas import EvaluationMetrics, EvaluationResponse
from app.services.evaluation_service import evaluate_dataset
from app.services.model_service import ModelService
from app.utils.logger import get_logger

logger = get_logger("routes.evaluate")
router = APIRouter(prefix="/api/v1", tags=["Evaluation"], dependencies=[Depends(verify_api_key)])


@router.post("/evaluate", response_model=EvaluationResponse, summary="Evaluate model against a labeled CSV")
async def evaluate_model(
    file: UploadFile = File(
        ...,
        description="UTF-8 CSV with actual 'fare' column plus raw NYC taxi columns or 25 preprocessed features.",
    ),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(require_model_available),
) -> EvaluationResponse:
    df, _ = await read_uploaded_csv(file, settings)
    metrics = await anyio.to_thread.run_sync(evaluate_dataset, df, model_service)
    logger.info(
        "Evaluation completed",
        extra={
            "format_detected": metrics["format_detected"],
            "total_records": metrics["total_records"],
            "scored_records": metrics["scored_records"],
            "coverage_pct": metrics["prediction_coverage_pct"],
        },
    )
    return EvaluationResponse(success=True, data=EvaluationMetrics(**metrics))
