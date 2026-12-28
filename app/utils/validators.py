"""Input validation helpers for trips, timestamps, and CSV uploads."""

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

SUPPORTED_PICKUP_BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens")
SUPPORTED_DROPOFF_BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")

_DISALLOWED_UPLOAD_EXTENSIONS = frozenset(
    {".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".onnx", ".exe", ".dll", ".sh", ".bat", ".py"}
)
_ALLOWED_CSV_EXTENSIONS = frozenset({".csv", ".txt"})
_ALLOWED_CSV_CONTENT_TYPES = frozenset(
    {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/octet-stream",
        "",
    }
)
_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]")


class ValidationFailure(ValueError):
    """Domain validation error mapped to HTTP 422."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR", details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


def parse_naive_nyc_timestamp(value: str, field_name: str) -> datetime:
    """Parse a timezone-free NYC local timestamp string strictly."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationFailure(f"{field_name} must be a non-empty timestamp string.")

    raw = value.strip()
    try:
        ts = pd.Timestamp(raw)
    except Exception as exc:
        raise ValidationFailure(
            f"Invalid {field_name} timestamp format. Use e.g. 'YYYY-MM-DD HH:MM:SS'."
        ) from exc

    if pd.isna(ts):
        raise ValidationFailure(f"Invalid {field_name} timestamp value.")

    if ts.tzinfo is not None:
        raise ValidationFailure(
            f"{field_name} must be a timezone-free NYC local timestamp (no 'Z' or UTC offset)."
        )

    return ts.to_pydatetime()


def ensure_finite(value: float, field_name: str) -> float:
    """Ensure numeric values are finite (reject NaN, Inf, -Inf)."""
    if not math.isfinite(value):
        raise ValidationFailure(f"{field_name} must be a finite number.")
    return float(value)


def normalize_and_validate_borough(value: str, field_name: str, allowed: Iterable[str]) -> str:
    """Strip whitespace and validate borough against fitted model categories."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationFailure(f"{field_name} must be a non-empty string.")
    cleaned = value.strip()
    allowed_tuple = tuple(allowed)
    if cleaned not in allowed_tuple:
        raise ValidationFailure(
            f"Unsupported {field_name}: '{cleaned}'. Supported values: {', '.join(allowed_tuple)}.",
            code="UNSUPPORTED_BOROUGH",
            details={"field": field_name, "value": cleaned, "allowed": list(allowed_tuple)},
        )
    return cleaned


def validate_upload_filename_and_type(filename: Optional[str], content_type: Optional[str]) -> str:
    """Strictly reject pickle/binary uploads and require CSV files."""
    raw_name = (filename or "").strip()
    if not raw_name:
        raise ValidationFailure("Uploaded file must have a filename ending in .csv.", code="INVALID_FILE_TYPE")

    base_name = Path(raw_name).name
    ext = Path(base_name).suffix.lower()

    if ext in _DISALLOWED_UPLOAD_EXTENSIONS:
        raise ValidationFailure(
            f"Uploading '{ext}' files is strictly prohibited. Only CSV files are accepted.",
            code="FORBIDDEN_FILE_TYPE",
        )

    if ext not in _ALLOWED_CSV_EXTENSIONS:
        raise ValidationFailure(
            f"Unsupported file extension '{ext or '(none)'}'. Please upload a .csv file.",
            code="INVALID_FILE_TYPE",
        )

    normalized_ct = (content_type or "").split(";")[0].strip().lower()
    if normalized_ct not in _ALLOWED_CSV_CONTENT_TYPES:
        raise ValidationFailure(
            f"Unsupported content type '{normalized_ct}'. Expected text/csv.",
            code="INVALID_FILE_TYPE",
        )

    safe_name = _FILENAME_SAFE_RE.sub("_", base_name)
    return safe_name or "upload.csv"


def validate_csv_bytes_signature(data: bytes) -> None:
    """Reject empty payloads, null-byte binaries, and Python pickle magic bytes."""
    if not data:
        raise ValidationFailure("Uploaded CSV file is empty.", code="EMPTY_FILE")

    # Python pickle protocol headers (protocols 2..5 start with 0x80 0x02..0x05; proto 0/1 check too)
    if len(data) >= 2 and data[0] == 0x80 and data[1] in (2, 3, 4, 5):
        raise ValidationFailure(
            "Binary pickle payloads are strictly prohibited. Upload a plain UTF-8 CSV file.",
            code="FORBIDDEN_FILE_CONTENT",
        )

    if b"\x00" in data[:4096]:
        raise ValidationFailure(
            "Uploaded file appears to be binary rather than a UTF-8 CSV file.",
            code="INVALID_FILE_CONTENT",
        )
