"""Deterministic preprocessing reusing fare_audit.prepare_trips exactly."""

from typing import Dict, List, Sequence, Tuple

import pandas as pd

from app.utils.validators import ValidationFailure, normalize_and_validate_borough
from fare_audit import REQUIRED, prepare_trips

FORBIDDEN_FEATURES = frozenset({"fare", "tip", "total"})


def extract_borough_levels(feature_names: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Derive supported pickup and dropoff borough levels directly from pipeline features."""
    pickup_prefix = "pickup_borough_"
    dropoff_prefix = "dropoff_borough_"
    pickup = [name[len(pickup_prefix):] for name in feature_names if name.startswith(pickup_prefix)]
    dropoff = [name[len(dropoff_prefix):] for name in feature_names if name.startswith(dropoff_prefix)]
    return pickup, dropoff


def prepare_single_trip(trip: Dict[str, object], feature_names: Sequence[str]) -> Tuple[pd.DataFrame, float]:
    """Validate and transform one raw trip dictionary into the exact 25-feature DataFrame.

    Returns (X_row, duration_seconds). Never performs scaling or polynomial expansion.
    """
    pickup_boroughs, dropoff_boroughs = extract_borough_levels(feature_names)
    pickup_b = normalize_and_validate_borough(
        str(trip["pickup_borough"]), "pickup_borough", pickup_boroughs
    )
    dropoff_b = normalize_and_validate_borough(
        str(trip["dropoff_borough"]), "dropoff_borough", dropoff_boroughs
    )

    row = {
        "pickup": trip["pickup"],
        "dropoff": trip["dropoff"],
        "passengers": trip["passengers"],
        "distance": trip["distance"],
        "tolls": trip["tolls"],
        "pickup_borough": pickup_b,
        "dropoff_borough": dropoff_b,
    }
    try:
        X, reason = prepare_trips(pd.DataFrame([row]), list(feature_names))
    except ValueError as exc:
        raise ValidationFailure(str(exc), code="PREPROCESSING_ERROR") from exc

    first_reason = str(reason.iloc[0])
    if first_reason:
        raise ValidationFailure(first_reason, code="INVALID_TRIP_DATA")

    duration_seconds = float(X["duration"].iloc[0])
    return X, duration_seconds


def prepare_batch_trips(receipts: pd.DataFrame, feature_names: Sequence[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """Vectorized preprocessing for raw NYC taxi receipt CSVs via fare_audit.prepare_trips."""
    missing = sorted(set(REQUIRED) - set(receipts.columns))
    if missing:
        raise ValidationFailure(
            "Missing required CSV columns: " + ", ".join(missing),
            code="MISSING_COLUMNS",
            details={"missing_columns": missing, "required_columns": list(REQUIRED)},
        )
    try:
        return prepare_trips(receipts, list(feature_names))
    except ValueError as exc:
        raise ValidationFailure(str(exc), code="PREPROCESSING_ERROR") from exc
