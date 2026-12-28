"""Evaluation service supporting raw NYC taxi CSVs and preprocessed 25-feature CSVs."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.services.model_service import ModelService
from app.services.preprocessing import prepare_batch_trips
from app.utils.validators import ValidationFailure
from fare_audit import REQUIRED


def evaluate_dataset(df: pd.DataFrame, model_service: ModelService) -> Dict[str, Any]:
    """Evaluate loaded pipeline against labeled CSV data using vectorized batch inference."""
    if "fare" not in df.columns:
        raise ValidationFailure(
            "Evaluation CSV must contain the actual base fare column named 'fare'.",
            code="MISSING_COLUMNS",
            details={"missing_columns": ["fare"]},
        )

    feature_names = model_service.feature_names
    total_records = len(df)
    if total_records == 0:
        raise ValidationFailure("Evaluation CSV contains no rows.", code="EMPTY_CSV")

    cols = set(df.columns)
    if set(REQUIRED).issubset(cols):
        format_detected = "raw_nyc_taxi"
        X, reason = prepare_batch_trips(df, feature_names)
        valid_feature_mask = reason.eq("")
    elif set(feature_names).issubset(cols):
        format_detected = "preprocessed_25_features"
        X = df[feature_names].apply(pd.to_numeric, errors="coerce").astype(float)
        valid_feature_mask = np.isfinite(X.to_numpy()).all(axis=1)
        valid_feature_mask = pd.Series(valid_feature_mask, index=X.index)
    else:
        missing_raw = sorted(set(REQUIRED) - cols)
        missing_feat = sorted(set(feature_names) - cols)
        raise ValidationFailure(
            "CSV does not match either raw NYC taxi format or the 25-feature preprocessed format.",
            code="UNSUPPORTED_CSV_SCHEMA",
            details={
                "missing_for_raw_format": missing_raw,
                "missing_for_25_feature_format": missing_feat,
            },
        )

    y_actual = pd.to_numeric(df["fare"], errors="coerce").astype(float).reset_index(drop=True)
    X = X.reset_index(drop=True)
    valid_feature_mask = valid_feature_mask.reset_index(drop=True)

    valid_fare_mask = np.isfinite(y_actual) & (y_actual >= 0)
    eligible_mask = valid_feature_mask & valid_fare_mask
    valid_records = int(eligible_mask.sum())
    invalid_records = total_records - valid_records

    scored_records = 0
    unusable_pred_records = 0
    r2_val = None
    mae_val = None
    mse_val = None
    rmse_val = None
    pct_within_2 = None

    if valid_records > 0:
        preds = model_service.predict_batch(X.loc[eligible_mask])
        usable_mask = np.isfinite(preds) & (preds > 0)
        unusable_pred_records = int((~usable_mask).sum())
        scored_records = int(usable_mask.sum())

        if scored_records > 0:
            y_scored = y_actual.loc[eligible_mask].to_numpy()[usable_mask]
            p_scored = preds[usable_mask]

            if scored_records >= 2:
                r2_val = round(float(r2_score(y_scored, p_scored)), 6)
            mae_raw = float(mean_absolute_error(y_scored, p_scored))
            mse_raw = float(mean_squared_error(y_scored, p_scored))
            mae_val = round(mae_raw, 4)
            mse_val = round(mse_raw, 4)
            rmse_val = round(float(np.sqrt(mse_raw)), 4)
            pct_within_2 = round(float(np.mean(np.abs(y_scored - p_scored) <= 2.0) * 100.0), 2)

    coverage_pct = round((scored_records / total_records) * 100.0, 2) if total_records else 0.0

    return {
        "format_detected": format_detected,
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "scored_records": scored_records,
        "unusable_prediction_records": unusable_pred_records,
        "prediction_coverage_pct": coverage_pct,
        "r2_score": r2_val,
        "mae_usd": mae_val,
        "mse_usd": mse_val,
        "rmse_usd": rmse_val,
        "pct_within_2_usd": pct_within_2,
        "currency": "USD",
    }
