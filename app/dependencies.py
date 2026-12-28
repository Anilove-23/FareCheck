"""FastAPI dependencies for services, API-key auth, and safe CSV uploads."""

import hmac
import io
import os
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import Depends, HTTPException, Request, Security, UploadFile, status
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.services.audit_service import AuditService, AuditUnavailableError
from app.services.model_service import ModelService, ModelUnavailableError
from app.utils.csv_safety import TempReportStore
from app.utils.validators import (
    ValidationFailure,
    validate_csv_bytes_signature,
    validate_upload_filename_and_type,
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_audit_service(request: Request) -> AuditService:
    return request.app.state.audit_service


def get_report_store(request: Request) -> TempReportStore:
    return request.app.state.report_store


def require_model_available(
    model_service: ModelService = Depends(get_model_service),
) -> ModelService:
    if not model_service.is_available:
        raise ModelUnavailableError(
            model_service.load_error or "Trained model pipeline is currently unavailable."
        )
    return model_service


def require_audit_available(
    audit_service: AuditService = Depends(get_audit_service),
) -> AuditService:
    if not audit_service.is_available:
        raise AuditUnavailableError(
            audit_service.unavailable_reason or "Calibrated auditing engine is currently unavailable."
        )
    return audit_service


def verify_api_key(
    request: Request,
    provided_key: Optional[str] = Security(api_key_header),
) -> None:
    """Optional X-API-Key auth controlled via the API_KEY environment variable."""
    settings: Settings = request.app.state.settings
    if not settings.api_key:
        return
    if not provided_key or not hmac.compare_digest(provided_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


async def read_uploaded_csv(file: UploadFile, settings: Settings) -> tuple[pd.DataFrame, str]:
    """Safely stream upload to a temp file, validate size/signature/rows, parse CSV, and clean up."""
    safe_filename = validate_upload_filename_and_type(file.filename, file.content_type)
    max_bytes = settings.max_upload_size_bytes

    tmp_dir = settings.temp_dir or None
    if tmp_dir:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(prefix="fc_upload_", suffix=".csv", dir=tmp_dir)
    tmp_path = Path(tmp_path_str)
    total_read = 0
    first_chunk = b""

    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                if not first_chunk:
                    first_chunk = chunk[:4096]
                    validate_csv_bytes_signature(first_chunk)
                total_read += len(chunk)
                if total_read > max_bytes:
                    raise ValidationFailure(
                        f"Uploaded file exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
                        code="FILE_TOO_LARGE",
                    )
                out.write(chunk)

        if total_read == 0:
            raise ValidationFailure("Uploaded CSV file is empty.", code="EMPTY_FILE")

        # Validate line count / row limit before loading entire frame blindly
        try:
            df = pd.read_csv(
                tmp_path,
                nrows=settings.max_csv_rows + 1,
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            raise ValidationFailure(
                "Uploaded CSV must be valid UTF-8 text.",
                code="INVALID_ENCODING",
            ) from exc
        except pd.errors.EmptyDataError as exc:
            raise ValidationFailure("Uploaded CSV file contains no readable data.", code="EMPTY_CSV") from exc
        except Exception as exc:
            raise ValidationFailure(f"Failed to parse CSV file: {exc}", code="CSV_PARSE_ERROR") from exc

        if len(df) > settings.max_csv_rows:
            raise ValidationFailure(
                f"Uploaded CSV exceeds the maximum row limit of {settings.max_csv_rows:,} rows.",
                code="ROW_LIMIT_EXCEEDED",
            )

        if df.empty:
            raise ValidationFailure("Uploaded CSV contains a header but zero data rows.", code="EMPTY_CSV")

        return df, safe_filename
    finally:
        await file.close()
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
