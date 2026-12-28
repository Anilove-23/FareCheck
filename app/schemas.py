"""Pydantic request and response schemas for FareCheck API."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.utils.validators import ensure_finite, parse_naive_nyc_timestamp

AuditStatus = Literal["Normal", "Review", "High priority", "Check data", "Outside range"]


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail
    request_id: Optional[str] = None


class RootResponse(BaseModel):
    name: str
    version: str
    status: str
    docs_url: str
    redoc_url: str
    openapi_url: str


class HealthComponent(BaseModel):
    available: bool
    status: str
    path: Optional[str] = None
    reason: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    app_name: str
    version: str
    model: HealthComponent
    audit_engine: HealthComponent


class ModelInfoResponse(BaseModel):
    success: bool = True
    data: Dict[str, Any]


class TripRequest(BaseModel):
    """Raw NYC taxi trip details required by the 25-feature pipeline."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pickup": "2019-04-03 12:00:00",
                "dropoff": "2019-04-03 12:18:00",
                "distance": 3.0,
                "passengers": 1,
                "tolls": 0,
                "pickup_borough": "Manhattan",
                "dropoff_borough": "Manhattan",
            }
        }
    )

    pickup: str = Field(..., description="Timezone-free NYC local pickup timestamp.")
    dropoff: str = Field(..., description="Timezone-free NYC local dropoff timestamp.")
    distance: float = Field(..., gt=0, description="Trip distance in miles (must be positive).")
    passengers: int = Field(..., ge=1, description="Integer passenger count (>= 1).")
    tolls: float = Field(default=0.0, ge=0, description="Tolls amount in USD (>= 0).")
    pickup_borough: str = Field(..., min_length=1, description="Pickup NYC borough name.")
    dropoff_borough: str = Field(..., min_length=1, description="Dropoff NYC borough name.")

    @field_validator("distance")
    @classmethod
    def _finite_distance(cls, value: float) -> float:
        return ensure_finite(value, "distance")

    @field_validator("tolls")
    @classmethod
    def _finite_tolls(cls, value: float) -> float:
        return ensure_finite(value, "tolls")

    @field_validator("pickup_borough", "dropoff_borough")
    @classmethod
    def _strip_borough(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Borough name cannot be empty.")
        return cleaned

    @field_validator("passengers", mode="before")
    @classmethod
    def _reject_bool_or_float_passengers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("passengers must be an integer, not a boolean.")
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError("passengers must be a whole integer.")
            return int(value)
        return value

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "TripRequest":
        pickup_dt = parse_naive_nyc_timestamp(self.pickup, "pickup")
        dropoff_dt = parse_naive_nyc_timestamp(self.dropoff, "dropoff")
        if dropoff_dt <= pickup_dt:
            raise ValueError("dropoff timestamp must be strictly after pickup timestamp.")
        return self


class PredictionData(BaseModel):
    predicted_fare: float
    currency: str = "USD"
    duration_seconds: float
    distance_miles: float


class PredictionResponse(BaseModel):
    success: bool = True
    data: PredictionData


class AuditRequest(TripRequest):
    """Trip details plus the actual charged base fare for auditing."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "receipt_id": "REC-1001",
                "pickup": "2019-04-03 12:00:00",
                "dropoff": "2019-04-03 12:18:00",
                "distance": 3.0,
                "passengers": 1,
                "tolls": 0,
                "pickup_borough": "Manhattan",
                "dropoff_borough": "Manhattan",
                "fare": 22.0,
            }
        }
    )

    fare: float = Field(..., ge=0, description="Actual charged base fare in USD (excluding tip/tolls/taxes).")
    receipt_id: Optional[str] = Field(default=None, description="Optional caller receipt identifier.")

    @field_validator("fare")
    @classmethod
    def _finite_fare(cls, value: float) -> float:
        return ensure_finite(value, "fare")


class AuditThresholds(BaseModel):
    review_above_usd: Optional[float] = None
    high_above_usd: Optional[float] = None


class AuditResultData(BaseModel):
    receipt_id: Optional[str] = None
    actual_fare: float
    predicted_fare: Optional[float] = None
    excess_amount: Optional[float] = None
    percentage_deviation: Optional[float] = None
    distance_miles: float
    duration_seconds: float
    distance_band: Optional[str] = None
    thresholds: AuditThresholds
    status: AuditStatus
    explanation: str
    disclaimer: str = "Flagged receipts require human verification and do not represent confirmed fraud."


class AuditResponse(BaseModel):
    success: bool = True
    data: AuditResultData


class BulkAuditSummary(BaseModel):
    total_rows: int
    scored_rows: int
    unscored_rows: int
    invalid_rows: int
    outside_range_rows: int
    model_coverage_pct: float
    status_counts: Dict[str, int]
    total_excess_usd_flagged: float
    mean_excess_usd_scored: Optional[float] = None
    max_excess_usd_scored: Optional[float] = None
    review_queue_default_budget: int
    report_id: str
    download_url: str
    preview: List[Dict[str, Any]]
    disclaimer: str = "Flagged receipts require human verification and do not represent confirmed fraud."


class BulkAuditResponse(BaseModel):
    success: bool = True
    data: BulkAuditSummary


class PriorityQueueSummary(BaseModel):
    total_rows: int
    scored_rows: int
    model_coverage_pct: float
    flagged_rows_total: int
    budget_requested: int
    budget_pct_effective: float
    returned_rows: int
    status_counts: Dict[str, int]
    queue: List[Dict[str, Any]]
    report_id: Optional[str] = None
    download_url: Optional[str] = None
    disclaimer: str = "Flagged receipts require human verification and do not represent confirmed fraud."


class PriorityQueueResponse(BaseModel):
    success: bool = True
    data: PriorityQueueSummary


class EvaluationMetrics(BaseModel):
    format_detected: Literal["raw_nyc_taxi", "preprocessed_25_features"]
    total_records: int
    valid_records: int
    invalid_records: int
    scored_records: int
    unusable_prediction_records: int
    prediction_coverage_pct: float
    r2_score: Optional[float] = None
    mae_usd: Optional[float] = None
    mse_usd: Optional[float] = None
    rmse_usd: Optional[float] = None
    pct_within_2_usd: Optional[float] = None
    currency: str = "USD"


class EvaluationResponse(BaseModel):
    success: bool = True
    data: EvaluationMetrics
