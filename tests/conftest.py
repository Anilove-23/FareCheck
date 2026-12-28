"""Shared pytest fixtures for FareCheck API tests."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app
from fare_audit import FareAudit

SAMPLE_TRIP = {
    "pickup": "2019-04-03 12:00:00",
    "dropoff": "2019-04-03 12:18:00",
    "distance": 3.0,
    "passengers": 1,
    "tolls": 0.0,
    "pickup_borough": "Manhattan",
    "dropoff_borough": "Manhattan",
}


@pytest.fixture(scope="session")
def loaded_pipeline():
    """Load the original read-only pipeline.pkl directly for parity checks."""
    pipeline_path = PROJECT_ROOT / "pipeline.pkl"
    with open(pipeline_path, "rb") as handle:
        return pickle.load(handle)


@pytest.fixture(scope="session")
def calibrated_audit_path(tmp_path_factory, loaded_pipeline) -> Path:
    """Create a temporary calibrated FareAudit pickle inside pytest's temp dir only.

    Never writes to the project repository or alters pipeline.pkl.
    """
    csv_path = PROJECT_ROOT / "cleaned_taxi_data.csv"
    df = pd.read_csv(csv_path)
    df["dropoff"] = pd.to_datetime(
        {
            "year": df["dropoff_year"],
            "month": df["dropoff_month"],
            "day": df["dropoff_day"],
            "hour": df["dropoff_hour"],
            "minute": df["dropoff_minute"],
            "second": df["dropoff_second"],
        }
    )
    df = df.sort_values("dropoff").reset_index(drop=True)
    feature_cols = list(loaded_pipeline.feature_names_in_)
    split_idx = int(len(df) * 0.8)
    X_train = df.loc[: split_idx - 1, feature_cols]
    y_train = df.loc[: split_idx - 1, "fare"]

    engine = FareAudit.calibrate(loaded_pipeline, X_train, y_train)
    temp_dir = tmp_path_factory.mktemp("audit_artifact")
    out_path = temp_dir / "audit_engine.pkl"
    with open(out_path, "wb") as handle:
        pickle.dump(engine, handle)
    return out_path


@pytest.fixture()
def client_no_audit(tmp_path):
    """TestClient mirroring default repository state (pipeline.pkl present, audit_engine.pkl missing)."""
    settings = Settings(
        model_path="pipeline.pkl",
        audit_engine_path=str(tmp_path / "missing_audit_engine.pkl"),
        rate_limit_enabled=False,
        temp_dir=str(tmp_path / "reports"),
        api_key=None,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def client_with_audit(tmp_path, calibrated_audit_path):
    """TestClient with both pipeline.pkl and a temp calibrated FareAudit artifact."""
    settings = Settings(
        model_path="pipeline.pkl",
        audit_engine_path=str(calibrated_audit_path),
        rate_limit_enabled=False,
        temp_dir=str(tmp_path / "reports"),
        api_key=None,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def client_missing_model(tmp_path):
    """TestClient where pipeline.pkl is missing to verify graceful failure handling."""
    settings = Settings(
        model_path=str(tmp_path / "nonexistent_pipeline.pkl"),
        audit_engine_path=str(tmp_path / "missing_audit_engine.pkl"),
        rate_limit_enabled=False,
        temp_dir=str(tmp_path / "reports"),
        api_key=None,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def make_raw_receipt_df(n_rows: int = 50, include_invalid: bool = False) -> pd.DataFrame:
    """Build a synthetic raw NYC taxi receipt DataFrame for testing."""
    rng = np.random.default_rng(42)
    distances = np.round(rng.uniform(0.6, 12.0, size=n_rows), 2)
    durations = (distances * rng.uniform(180, 420, size=n_rows)).astype(int)
    pickups = pd.Timestamp("2019-03-15 08:00:00") + pd.to_timedelta(np.arange(n_rows) * 15, unit="s")
    dropoffs = pickups + pd.to_timedelta(durations, unit="s")
    fares = np.round(2.5 + 2.75 * distances + 0.008 * durations, 2)
    # Inject a few unusually high charges to exercise Review and High priority tiers
    if n_rows >= 20:
        fares[0] += 25.0
        fares[1] += 15.0
        fares[2] += 3.0
        fares[3] += 12.0

    boroughs = ["Manhattan", "Queens", "Brooklyn", "Bronx"]
    df = pd.DataFrame(
        {
            "receipt_id": [f"REC-{i + 1:06d}" for i in range(n_rows)],
            "pickup": pickups.strftime("%Y-%m-%d %H:%M:%S"),
            "dropoff": dropoffs.strftime("%Y-%m-%d %H:%M:%S"),
            "passengers": rng.integers(1, 5, size=n_rows),
            "distance": distances,
            "tolls": np.where(distances > 8.0, 5.76, 0.0),
            "pickup_borough": rng.choice(boroughs, size=n_rows),
            "dropoff_borough": rng.choice(boroughs, size=n_rows),
            "fare": fares,
        }
    )

    if include_invalid and n_rows >= 10:
        df.loc[4, "distance"] = -1.0  # Check data
        df.loc[5, "pickup_borough"] = "Staten Island"  # Check data (unseen pickup borough)
        df.loc[6, "dropoff"] = df.loc[6, "pickup"]  # Check data (non-positive duration)
        df.loc[7, "distance"] = 99.0  # Outside range
        df.loc[8, "fare"] = np.nan  # Check data (missing fare)
        df.loc[9, "receipt_id"] = "=CMD|' /C calc'!A0"  # CSV formula injection test

    return df
