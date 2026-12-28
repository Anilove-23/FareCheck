"""Auditing service wrapping the existing FareAudit implementation without recalibrating."""

import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.config import Settings
from app.utils.logger import get_logger
from app.utils.validators import ValidationFailure
from fare_audit import FareAudit

logger = get_logger("audit_service")

EXPORT_INSTRUCTIONS = (
    "Run this snippet once in fare.ipynb after calibrating `engine` (cell 80):\n"
    "  import pickle\n"
    "  with open('audit_engine.pkl', 'wb') as f:\n"
    "      pickle.dump(engine, f)"
)


class AuditUnavailableError(RuntimeError):
    """Raised when the calibrated FareAudit artifact is missing or unusable."""


def _clean_json_value(value: Any) -> Any:
    """Convert numpy/pandas scalars and NaNs into JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    return str(value) if not isinstance(value, (str, dict, list)) else value


def _dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({k: _clean_json_value(v) for k, v in row.items()})
    return records


class AuditService:
    """Loads a pre-calibrated FareAudit artifact once at startup (never recalibrates)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.audit_path: Path = settings.resolve_path(settings.audit_engine_path)
        self.engine: Optional[FareAudit] = None
        self.unavailable_reason: Optional[str] = None
        self.compatibility_warnings: List[str] = []

    @property
    def is_available(self) -> bool:
        return self.engine is not None and not self.unavailable_reason

    @property
    def limits(self) -> Optional[pd.DataFrame]:
        return self.engine.limits if self.engine is not None else None

    def load(self) -> None:
        """Load saved calibrated FareAudit engine if present. Never calls calibrate()."""
        self.engine = None
        self.unavailable_reason = None
        self.compatibility_warnings = []

        if not self.audit_path.exists():
            self.unavailable_reason = (
                f"Calibrated auditing artifact not found at '{self.audit_path.name}'. "
                "The FareAudit engine exists only in memory inside fare.ipynb until exported. "
                "Prediction endpoints remain operational. "
                + EXPORT_INSTRUCTIONS
            )
            logger.warning(
                "Audit engine artifact missing; audit endpoints will return HTTP 503",
                extra={"audit_path": str(self.audit_path)},
            )
            return

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with open(self.audit_path, "rb") as handle:
                    loaded = pickle.load(handle)

            for item in caught:
                self.compatibility_warnings.append(f"{item.category.__name__}: {item.message}")

            self._validate_engine(loaded)
            self.engine = loaded
            logger.info(
                "Calibrated FareAudit engine loaded successfully",
                extra={
                    "audit_path": str(self.audit_path),
                    "distance_bands": list(loaded.thresholds.index.astype(str)),
                },
            )
        except Exception as exc:
            self.engine = None
            self.unavailable_reason = (
                f"Failed to load auditing artifact '{self.audit_path.name}': {exc}"
            )
            logger.exception("Failed to load FareAudit artifact", extra={"audit_path": str(self.audit_path)})

    @staticmethod
    def _validate_engine(obj: Any) -> None:
        if not isinstance(obj, FareAudit):
            raise TypeError(f"Expected FareAudit instance, got {type(obj).__name__}.")
        if not hasattr(obj, "model") or not hasattr(obj.model, "predict"):
            raise ValueError("Loaded FareAudit object is missing a valid fitted model.")
        if not isinstance(obj.thresholds, pd.DataFrame) or not {"review_usd", "high_usd"}.issubset(
            obj.thresholds.columns
        ):
            raise ValueError("Loaded FareAudit thresholds DataFrame is missing required columns.")
        if not isinstance(obj.limits, pd.DataFrame) or not {"distance", "duration", "passengers", "tolls"}.issubset(
            obj.limits.columns
        ):
            raise ValueError("Loaded FareAudit limits DataFrame is missing required columns.")

    def _require_engine(self) -> FareAudit:
        if not self.is_available or self.engine is None:
            raise AuditUnavailableError(
                self.unavailable_reason or "Calibrated auditing engine is unavailable."
            )
        return self.engine

    def audit_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Audit a single raw taxi receipt using FareAudit.audit directly."""
        engine = self._require_engine()
        receipt = {
            "pickup": payload["pickup"],
            "dropoff": payload["dropoff"],
            "passengers": payload["passengers"],
            "distance": payload["distance"],
            "tolls": payload["tolls"],
            "pickup_borough": payload["pickup_borough"],
            "dropoff_borough": payload["dropoff_borough"],
            "fare": payload["fare"],
        }
        if payload.get("receipt_id") is not None:
            receipt["receipt_id"] = payload["receipt_id"]

        try:
            report = engine.audit(receipt)
        except ValueError as exc:
            raise ValidationFailure(str(exc), code="AUDIT_VALIDATION_ERROR") from exc

        row = report.iloc[0]
        expected = _clean_json_value(row["expected_fare"])
        gap = _clean_json_value(row["gap_usd"])
        dev_pct = _clean_json_value(row["deviation_pct"])
        low = _clean_json_value(row["review_above_usd"])
        high = _clean_json_value(row["high_above_usd"])
        band = _clean_json_value(row["distance_band"])
        receipt_id = payload.get("receipt_id")

        return {
            "receipt_id": str(receipt_id) if receipt_id is not None else None,
            "actual_fare": round(float(row["fare"]), 2),
            "predicted_fare": round(expected, 2) if expected is not None else None,
            "excess_amount": round(gap, 2) if gap is not None else None,
            "percentage_deviation": round(dev_pct, 2) if dev_pct is not None else None,
            "distance_miles": float(row["distance_mi"]),
            "duration_seconds": float(row["duration_sec"]),
            "distance_band": str(band) if band is not None else None,
            "thresholds": {
                "review_above_usd": round(low, 2) if low is not None else None,
                "high_above_usd": round(high, 2) if high is not None else None,
            },
            "status": str(row["status"]),
            "explanation": str(row["reason"]),
        }

    def audit_bulk(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
        """Run vectorized batch audit using FareAudit.audit (single model.predict call)."""
        engine = self._require_engine()
        if "fare" not in df.columns:
            raise ValidationFailure(
                "Missing required column 'fare' (actual charged base fare in USD).",
                code="MISSING_COLUMNS",
                details={"missing_columns": ["fare"]},
            )

        try:
            report = engine.audit(df)
        except ValueError as exc:
            raise ValidationFailure(str(exc), code="AUDIT_VALIDATION_ERROR") from exc

        total_rows = len(report)
        scored_mask = report["expected_fare"].notna()
        scored_rows = int(scored_mask.sum())
        status_counts = {
            status: int(report["status"].eq(status).sum())
            for status in ["Normal", "Review", "High priority", "Check data", "Outside range"]
        }
        flagged_mask = report["status"].isin(["Review", "High priority"])
        total_excess_flagged = float(report.loc[flagged_mask, "gap_usd"].clip(lower=0).sum())
        coverage_pct = round((scored_rows / total_rows) * 100.0, 2) if total_rows else 0.0

        mean_excess: Optional[float] = None
        max_excess: Optional[float] = None
        if scored_rows > 0:
            mean_excess = round(float(report.loc[scored_mask, "gap_usd"].mean()), 2)
            max_excess = round(float(report.loc[scored_mask, "gap_usd"].max()), 2)

        preview_df = report.head(50).copy()
        for col in ("expected_fare", "gap_usd", "deviation_pct", "review_above_usd", "high_above_usd"):
            preview_df[col] = pd.to_numeric(preview_df[col], errors="coerce").round(4)

        summary = {
            "total_rows": total_rows,
            "scored_rows": scored_rows,
            "unscored_rows": total_rows - scored_rows,
            "invalid_rows": status_counts["Check data"],
            "outside_range_rows": status_counts["Outside range"],
            "model_coverage_pct": coverage_pct,
            "status_counts": status_counts,
            "total_excess_usd_flagged": round(total_excess_flagged, 2),
            "mean_excess_usd_scored": mean_excess,
            "max_excess_usd_scored": max_excess,
            "review_queue_default_budget": total_rows // 100,
            "preview": _dataframe_to_records(preview_df),
        }
        return report, summary

    def build_priority_queue(
        self,
        df: pd.DataFrame,
        budget: Optional[int] = None,
        budget_pct: Optional[float] = None,
    ) -> tuple[pd.DataFrame, Dict[str, Any]]:
        """Generate ranked priority queue reusing FareAudit.review_queue."""
        engine = self._require_engine()
        report, audit_summary = self.audit_bulk(df)
        total_rows = len(report)

        if budget is not None:
            if budget < 0:
                raise ValidationFailure("budget must be a non-negative integer.", code="INVALID_BUDGET")
            effective_budget = int(budget)
        elif budget_pct is not None:
            if not (0.0 < budget_pct <= 1.0):
                raise ValidationFailure("budget_pct must be in the interval (0, 1].", code="INVALID_BUDGET")
            effective_budget = int(total_rows * budget_pct)
        else:
            effective_budget = total_rows // 100  # Exact FareAudit.review_queue default (floor 1%)

        queue_df = FareAudit.review_queue(report, budget=effective_budget)
        flagged_total = (
            audit_summary["status_counts"]["High priority"] + audit_summary["status_counts"]["Review"]
        )

        display_df = queue_df.copy()
        for col in ("expected_fare", "gap_usd", "deviation_pct", "review_above_usd", "high_above_usd"):
            display_df[col] = pd.to_numeric(display_df[col], errors="coerce").round(4)

        effective_pct = round((effective_budget / total_rows) * 100.0, 2) if total_rows else 0.0
        summary = {
            "total_rows": total_rows,
            "scored_rows": audit_summary["scored_rows"],
            "model_coverage_pct": audit_summary["model_coverage_pct"],
            "flagged_rows_total": flagged_total,
            "budget_requested": effective_budget,
            "budget_pct_effective": effective_pct,
            "returned_rows": len(queue_df),
            "status_counts": audit_summary["status_counts"],
            "queue": _dataframe_to_records(display_df),
        }
        return queue_df, summary
