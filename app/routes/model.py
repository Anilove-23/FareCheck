"""Model inspection metadata endpoint."""

from fastapi import APIRouter, Depends

from app.dependencies import require_model_available, verify_api_key
from app.schemas import ModelInfoResponse
from app.services.model_service import ModelService

router = APIRouter(prefix="/api/v1/model", tags=["Model"], dependencies=[Depends(verify_api_key)])


@router.get("/info", response_model=ModelInfoResponse, summary="Get verified loaded model metadata")
def model_info(model_service: ModelService = Depends(require_model_available)) -> ModelInfoResponse:
    return ModelInfoResponse(success=True, data=model_service.get_info())
