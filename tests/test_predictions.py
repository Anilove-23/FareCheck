"""Prediction, validation, overnight trip, evaluation, and exact parity tests."""

import math

import pandas as pd
import pytest

from app.config import PROJECT_ROOT
from fare_audit import prepare_trips
from tests.conftest import SAMPLE_TRIP


def test_predict_success_and_parity_with_saved_pipeline(client_no_audit, loaded_pipeline):
    resp = client_no_audit.post("/api/v1/predict", json=SAMPLE_TRIP)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    data = body["data"]

    # Independent direct call to original pipeline.pkl
    X, reason = prepare_trips(pd.DataFrame([SAMPLE_TRIP]), loaded_pipeline.feature_names_in_)
    assert reason.iloc[0] == ""
    direct_pred = float(loaded_pipeline.predict(X)[0])

    assert data["currency"] == "USD"
    assert data["duration_seconds"] == 1080.0
    assert data["distance_miles"] == 3.0
    assert math.isclose(data["predicted_fare"], round(direct_pred, 2), abs_tol=1e-9)
    assert data["predicted_fare"] == 14.09


@pytest.mark.parametrize(
    "trip",
    [
        {
            "pickup": "2019-03-31 23:50:00",
            "dropoff": "2019-04-01 00:10:00",
            "distance": 4.2,
            "passengers": 2,
            "tolls": 0.0,
            "pickup_borough": "Manhattan",
            "dropoff_borough": "Brooklyn",
        },
        {
            "pickup": "2019-03-18 09:15:00",
            "dropoff": "2019-03-18 09:52:30",
            "distance": 11.4,
            "passengers": 1,
            "tolls": 5.76,
            "pickup_borough": "Queens",
            "dropoff_borough": "Manhattan",
        },
        {
            "pickup": "2019-03-22 14:00:00",
            "dropoff": "2019-03-22 14:06:00",
            "distance": 0.9,
            "passengers": 3,
            "tolls": 0.0,
            "pickup_borough": "Bronx",
            "dropoff_borough": "Bronx",
        },
    ],
)
def test_prediction_parity_multiple_trips_including_overnight(client_no_audit, loaded_pipeline, trip):
    resp = client_no_audit.post("/api/v1/predict", json=trip)
    assert resp.status_code == 200
    data = resp.json()["data"]

    X, reason = prepare_trips(pd.DataFrame([trip]), loaded_pipeline.feature_names_in_)
    assert reason.iloc[0] == ""
    direct_pred = float(loaded_pipeline.predict(X)[0])
    direct_dur = float(X["duration"].iloc[0])

    assert data["duration_seconds"] == direct_dur
    assert math.isclose(data["predicted_fare"], round(direct_pred, 2), abs_tol=1e-9)


def test_overnight_trip_duration_calculation(client_no_audit):
    overnight = {
        **SAMPLE_TRIP,
        "pickup": "2019-03-31 23:45:00",
        "dropoff": "2019-04-01 00:05:00",
    }
    resp = client_no_audit.post("/api/v1/predict", json=overnight)
    assert resp.status_code == 200
    assert resp.json()["data"]["duration_seconds"] == 1200.0


@pytest.mark.parametrize(
    "override,expected_status",
    [
        ({"distance": 0}, 422),
        ({"distance": -2.5}, 422),
        ({"passengers": 0}, 422),
        ({"passengers": 1.5}, 422),
        ({"tolls": -1.0}, 422),
        ({"pickup": "not-a-date"}, 422),
        ({"pickup": "2019-04-03T12:00:00Z"}, 422),
        ({"dropoff": "2019-04-03 11:59:59"}, 422),  # dropoff before pickup
        ({"dropoff": "2019-04-03 12:00:00"}, 422),  # zero duration
        ({"pickup_borough": "Staten Island"}, 422),  # not in fitted pickup columns
        ({"pickup_borough": "Atlantis"}, 422),  # unknown borough
        ({"dropoff_borough": "UnknownCity"}, 422),  # unknown borough
        ({"dropoff": "2019-04-05 12:00:00"}, 422),  # extreme 48h duration outside range
        ({"distance": 200.0}, 422),  # extreme distance outside range
    ],
)
def test_predict_validation_errors(client_no_audit, override, expected_status):
    payload = {**SAMPLE_TRIP, **override}
    resp = client_no_audit.post("/api/v1/predict", json=payload)
    assert resp.status_code == expected_status
    assert resp.json()["success"] is False


def test_predict_missing_required_fields(client_no_audit):
    resp = client_no_audit.post("/api/v1/predict", json={"distance": 3.0})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "INVALID_REQUEST"


def test_evaluate_endpoint_with_cleaned_taxi_data(client_no_audit):
    csv_bytes = (PROJECT_ROOT / "cleaned_taxi_data.csv").read_bytes()
    resp = client_no_audit.post(
        "/api/v1/evaluate",
        files={"file": ("cleaned_taxi_data.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["format_detected"] == "preprocessed_25_features"
    assert data["total_records"] == 6291
    assert data["valid_records"] > 6000
    assert data["scored_records"] > 6000
    assert data["prediction_coverage_pct"] > 95.0
    assert data["r2_score"] is not None
    assert data["mae_usd"] is not None
    assert data["mse_usd"] is not None
    assert data["rmse_usd"] is not None
    assert 0.0 <= data["pct_within_2_usd"] <= 100.0
