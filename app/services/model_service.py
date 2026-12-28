"""Read-only ML pipeline loader, metadata inspector, and batch inference service."""

import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from app.config import Settings
from app.services.preprocessing import FORBIDDEN_FEATURES, extract_borough_levels
from app.utils.logger import get_logger
from app.utils.validators import ValidationFailure

logger = get_logger("model_service")


class ModelUnavailableError(RuntimeError):
    """Raised when the trained pipeline artifact cannot be used for inference."""


class ModelService:
    """Manages the fitted scikit-learn pipeline loaded once at startup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_path: Path = settings.resolve_path(settings.model_path)
        self.pipeline: Optional[Pipeline] = None
        self.feature_names: List[str] = []
        self.supported_pickup_boroughs: List[str] = []
        self.supported_dropoff_boroughs: List[str] = []
        self.compatibility_warnings: List[str] = []
        self.artifact_size_bytes: Optional[int] = None
        self.load_error: Optional[str] = None
        self._metadata: Dict[str, Any] = {}

    @property
    def is_available(self) -> bool:
        return self.pipeline is not None and not self.load_error

    def load(self) -> None:
        """Load pipeline.pkl once during application lifespan without retraining."""
        self.pipeline = None
        self.load_error = None
        self.compatibility_warnings = []

        if not self.model_path.exists():
            self.load_error = f"Model artifact not found at '{self.model_path}'."
            logger.error("Model artifact missing", extra={"model_path": str(self.model_path)})
            return

        if self.model_path.suffix.lower() not in {".pkl", ".pickle"}:
            self.load_error = f"Unexpected model artifact extension: '{self.model_path.suffix}'."
            logger.error("Invalid model artifact extension", extra={"model_path": str(self.model_path)})
            return

        try:
            self.artifact_size_bytes = self.model_path.stat().st_size
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with open(self.model_path, "rb") as handle:
                    loaded = pickle.load(handle)

            for item in caught:
                msg = str(item.message)
                self.compatibility_warnings.append(f"{item.category.__name__}: {msg}")
                logger.warning(
                    "Model compatibility warning during load",
                    extra={"warning_category": item.category.__name__, "warning_message": msg},
                )

            if self.settings.strict_sklearn_version and any(
                "InconsistentVersionWarning" in w for w in self.compatibility_warnings
            ):
                raise ModelUnavailableError(
                    f"Scikit-learn version mismatch with runtime {sklearn.__version__}. "
                    "Install the matching version or disable STRICT_SKLEARN_VERSION."
                )

            self._validate_pipeline(loaded)
            self.pipeline = loaded
            self.feature_names = list(loaded.feature_names_in_)
            self.supported_pickup_boroughs, self.supported_dropoff_boroughs = extract_borough_levels(
                self.feature_names
            )
            self._metadata = self._inspect_metadata(loaded)

            logger.info(
                "Model pipeline loaded successfully",
                extra={
                    "model_path": str(self.model_path),
                    "input_features": len(self.feature_names),
                    "transformed_features": self._metadata.get("transformed_feature_count"),
                    "sklearn_version": sklearn.__version__,
                },
            )
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"Failed to load model artifact: {exc}"
            logger.exception("Failed to load model pipeline", extra={"model_path": str(self.model_path)})

    @staticmethod
    def _validate_pipeline(obj: Any) -> None:
        if not isinstance(obj, Pipeline):
            raise TypeError(f"Expected sklearn Pipeline in pipeline.pkl, got {type(obj).__name__}.")
        if not hasattr(obj, "predict"):
            raise TypeError("Loaded pipeline does not implement predict().")
        if not hasattr(obj, "feature_names_in_"):
            raise ValueError("Loaded pipeline is missing feature_names_in_ (must be fitted on a DataFrame).")
        names = list(obj.feature_names_in_)
        leaked = sorted(set(names) & FORBIDDEN_FEATURES)
        if leaked:
            raise ValueError(f"Billing leakage features detected in model inputs: {', '.join(leaked)}.")
        for req in ("distance", "duration"):
            if req not in names:
                raise ValueError(f"Expected required feature '{req}' in model pipeline.")

    def _inspect_metadata(self, pipe: Pipeline) -> Dict[str, Any]:
        steps_summary = []
        poly_degree: Optional[int] = None
        poly_columns: List[str] = []
        ridge_alpha: Optional[float] = None
        intercept: Optional[float] = None
        estimator_class: Optional[str] = None
        transformed_feature_count: Optional[int] = None

        for step_name, step in pipe.steps:
            steps_summary.append({"name": step_name, "type": type(step).__name__})

            # Inspect ColumnTransformer -> PolynomialFeatures
            if hasattr(step, "transformers"):
                for trans_name, transformer, cols in step.transformers:
                    if hasattr(transformer, "degree"):
                        poly_degree = int(transformer.degree)
                        if isinstance(cols, (list, tuple)):
                            poly_columns = [str(c) for c in cols]
            elif hasattr(step, "degree") and poly_degree is None:
                poly_degree = int(step.degree)

            # Inspect Scaler or downstream step for transformed feature count
            if hasattr(step, "n_features_in_") and step_name != pipe.steps[0][0]:
                transformed_feature_count = int(step.n_features_in_)

            # Inspect final regressor
            if step_name == pipe.steps[-1][0]:
                estimator_class = type(step).__name__
                if hasattr(step, "alpha"):
                    ridge_alpha = float(step.alpha)
                if hasattr(step, "intercept_"):
                    intercept = float(np.asarray(step.intercept_).ravel()[0])
                if hasattr(step, "coef_"):
                    transformed_feature_count = int(np.asarray(step.coef_).size)

        step_types = " + ".join(s["type"] for s in steps_summary)
        return {
            "model_type": f"Pipeline ({step_types})",
            "estimator_class": estimator_class,
            "pipeline_steps": steps_summary,
            "polynomial_degree": poly_degree,
            "polynomial_columns": poly_columns,
            "ridge_alpha": ridge_alpha,
            "intercept": round(intercept, 6) if intercept is not None else None,
            "input_feature_count": len(self.feature_names),
            "transformed_feature_count": transformed_feature_count,
            "expected_features": list(self.feature_names),
            "supported_pickup_boroughs": list(self.supported_pickup_boroughs),
            "supported_dropoff_boroughs": list(self.supported_dropoff_boroughs),
            "uses_tolls": "tolls" in self.feature_names,
            "has_billing_leakage": bool(set(self.feature_names) & FORBIDDEN_FEATURES),
            "runtime_sklearn_version": sklearn.__version__,
            "expected_sklearn_version": self.settings.expected_sklearn_version,
            "sklearn_version_compatible": len(self.compatibility_warnings) == 0,
            "compatibility_warnings": list(self.compatibility_warnings),
            "training_metadata": {
                "artifact_name": self.model_path.name,
                "artifact_size_bytes": self.artifact_size_bytes,
                "timestamp_convention": "Timezone-free NYC local timestamps (YYYY-MM-DD HH:MM:SS)",
                "feature_engineering": "Selective polynomial expansion handled inside saved pipeline",
                "note": (
                    "Performance metrics are not hardcoded. Upload a labeled CSV to "
                    "POST /api/v1/evaluate to compute live metrics against the loaded pipeline."
                ),
            },
        }

    def get_info(self) -> Dict[str, Any]:
        if not self.is_available:
            raise ModelUnavailableError(self.load_error or "Model pipeline is not loaded.")
        return self._metadata

    def get_extrapolation_bounds(self, audit_limits: Optional[pd.DataFrame] = None) -> Dict[str, Tuple[float, float]]:
        """Return safe prediction ranges from calibrated audit limits or conservative fallbacks."""
        if audit_limits is not None and not audit_limits.empty:
            bounds: Dict[str, Tuple[float, float]] = {}
            for col in audit_limits.columns:
                lo = float(audit_limits.loc["min", col])
                hi = float(audit_limits.loc["max", col])
                if col == "distance":
                    lo = max(lo, 0.0001)
                if col == "duration":
                    lo = max(lo, 0.0001)
                if col == "passengers":
                    lo = max(lo, 1.0)
                bounds[col] = (lo, hi)
            return bounds

        return {
            "distance": (self.settings.fallback_min_distance, self.settings.fallback_max_distance),
            "duration": (self.settings.fallback_min_duration, self.settings.fallback_max_duration),
            "passengers": (float(self.settings.fallback_min_passengers), float(self.settings.fallback_max_passengers)),
            "tolls": (self.settings.fallback_min_tolls, self.settings.fallback_max_tolls),
        }

    def validate_single_bounds(self, X: pd.DataFrame, audit_limits: Optional[pd.DataFrame] = None) -> None:
        """Prevent unreliable polynomial extrapolation on single-trip fare predictions."""
        if not self.settings.enforce_prediction_bounds:
            return
        bounds = self.get_extrapolation_bounds(audit_limits)
        for col, (lo, hi) in bounds.items():
            if col not in X.columns:
                continue
            val = float(X[col].iloc[0])
            if not (lo <= val <= hi):
                raise ValidationFailure(
                    f"Trip value for '{col}' ({val:g}) is outside the model's reliable range [{lo:g}, {hi:g}]. "
                    "Prediction declined to prevent unreliable polynomial extrapolation.",
                    code="OUTSIDE_MODEL_RANGE",
                    details={"feature": col, "value": val, "min": lo, "max": hi},
                )

    def predict_batch(self, X: pd.DataFrame) -> np.ndarray:
        """Run vectorized prediction on a validated DataFrame matching exact feature order."""
        if not self.is_available or self.pipeline is None:
            raise ModelUnavailableError(self.load_error or "Model pipeline is not loaded.")
        ordered = X[self.feature_names]
        preds = np.asarray(self.pipeline.predict(ordered), dtype=float)
        return preds

    def predict_single(self, X: pd.DataFrame, audit_limits: Optional[pd.DataFrame] = None) -> float:
        """Predict base fare for a single validated row with extrapolation & sanity checks."""
        self.validate_single_bounds(X, audit_limits=audit_limits)
        pred = float(self.predict_batch(X)[0])
        if not np.isfinite(pred) or pred <= 0:
            raise ValidationFailure(
                "Model returned an unusable fare estimate (non-finite or non-positive) for this trip.",
                code="UNUSABLE_PREDICTION",
            )
        return pred
