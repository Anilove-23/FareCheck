"""CSV formula-injection neutralization and bounded temporary report storage."""

import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_cell(value: object) -> object:
    """Neutralize spreadsheet formula injection in string cells."""
    if isinstance(value, str) and value.startswith(_DANGEROUS_PREFIXES):
        return "'" + value
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string/object/categorical cells protected from CSV formula injection."""
    safe = df.copy()
    for col in safe.columns:
        dtype = safe[col].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            safe[col] = safe[col].astype(object).map(sanitize_cell)
    return safe


def dataframe_to_safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes with formula-injection protection."""
    safe = sanitize_dataframe_for_csv(df)
    return safe.to_csv(index=False).encode("utf-8")


@dataclass
class StoredReport:
    report_id: str
    file_path: Path
    filename: str
    created_at: float
    expires_at: float
    row_count: int


class TempReportStore:
    """Thread-safe bounded temporary CSV report store with TTL cleanup."""

    def __init__(self, ttl_seconds: int = 900, max_reports: int = 20, base_dir: Optional[str] = None):
        self._ttl_seconds = ttl_seconds
        self._max_reports = max_reports
        self._base_dir = Path(base_dir) if base_dir else Path(tempfile.gettempdir()) / "farecheck_reports"
        self._lock = threading.Lock()
        self._reports: Dict[str, StoredReport] = {}

    def _ensure_dir(self) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _remove_file(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def _cleanup_unlocked(self, now: float) -> None:
        expired_ids = [rid for rid, item in self._reports.items() if item.expires_at <= now]
        for rid in expired_ids:
            item = self._reports.pop(rid)
            self._remove_file(item.file_path)

        while len(self._reports) >= self._max_reports:
            oldest_id = min(self._reports, key=lambda rid: self._reports[rid].created_at)
            oldest = self._reports.pop(oldest_id)
            self._remove_file(oldest.file_path)

    def save_dataframe(self, df: pd.DataFrame, filename: str = "farecheck_audit_report.csv") -> StoredReport:
        """Persist sanitized CSV report to a temporary file and return its metadata."""
        csv_bytes = dataframe_to_safe_csv_bytes(df)
        now = time.monotonic()
        report_id = uuid.uuid4().hex
        safe_filename = os.path.basename(filename) or "farecheck_audit_report.csv"

        with self._lock:
            self._ensure_dir()
            self._cleanup_unlocked(now)
            fd, raw_path = tempfile.mkstemp(
                prefix=f"fc_{report_id}_",
                suffix=".csv",
                dir=str(self._base_dir),
            )
            path = Path(raw_path)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(csv_bytes)
            except Exception:
                self._remove_file(path)
                raise

            record = StoredReport(
                report_id=report_id,
                file_path=path,
                filename=safe_filename,
                created_at=now,
                expires_at=now + self._ttl_seconds,
                row_count=len(df),
            )
            self._reports[report_id] = record
            return record

    def get(self, report_id: str) -> Optional[StoredReport]:
        """Look up a non-expired report by ID."""
        now = time.monotonic()
        with self._lock:
            expired_ids = [rid for rid, item in self._reports.items() if item.expires_at <= now]
            for rid in expired_ids:
                self._remove_file(self._reports.pop(rid).file_path)
            item = self._reports.get(report_id)
            if item and not item.file_path.exists():
                self._reports.pop(report_id, None)
                return None
            return item

    def delete(self, report_id: str) -> None:
        """Remove a specific report and delete its temporary file."""
        with self._lock:
            item = self._reports.pop(report_id, None)
        if item:
            self._remove_file(item.file_path)

    def clear_all(self) -> None:
        """Clean up all stored temporary reports (called on application shutdown)."""
        with self._lock:
            items = list(self._reports.values())
            self._reports.clear()
        for item in items:
            self._remove_file(item.file_path)
