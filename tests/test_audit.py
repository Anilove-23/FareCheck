"""Auditing, 503 unavailability, bulk CSV (20k rows), priority queue, and safety tests."""

import io
import math

import pandas as pd

from tests.conftest import SAMPLE_TRIP, make_raw_receipt_df


def test_audit_endpoints_return_503_when_artifact_missing(client_no_audit):
    single = client_no_audit.post("/api/v1/audit", json={**SAMPLE_TRIP, "fare": 22.0})
    assert single.status_code == 503
    assert single.json()["error"]["code"] == "AUDIT_ENGINE_UNAVAILABLE"

    csv_buf = make_raw_receipt_df(5).to_csv(index=False).encode("utf-8")
    bulk = client_no_audit.post(
        "/api/v1/audit/bulk",
        files={"file": ("receipts.csv", csv_buf, "text/csv")},
    )
    assert bulk.status_code == 503
    assert bulk.json()["error"]["code"] == "AUDIT_ENGINE_UNAVAILABLE"

    priority = client_no_audit.post(
        "/api/v1/audit/priority",
        files={"file": ("receipts.csv", csv_buf, "text/csv")},
    )
    assert priority.status_code == 503
    assert priority.json()["error"]["code"] == "AUDIT_ENGINE_UNAVAILABLE"


def test_single_audit_statuses_and_fare_independence(client_with_audit):
    # Matches notebook cell 82: changing charged fare must NOT change predicted fare.
    predicted_values = []
    statuses = []
    for charged in (14.0, 15.5, 22.0):
        resp = client_with_audit.post(
            "/api/v1/audit",
            json={**SAMPLE_TRIP, "receipt_id": f"R-{charged}", "fare": charged},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        predicted_values.append(data["predicted_fare"])
        statuses.append(data["status"])
        assert data["distance_band"] == "2–5 mi"
        assert data["thresholds"]["review_above_usd"] is not None
        assert data["thresholds"]["high_above_usd"] is not None
        assert math.isclose(data["excess_amount"], round(charged - data["predicted_fare"], 2), abs_tol=0.02)

    assert predicted_values[0] == predicted_values[1] == predicted_values[2] == 14.09
    assert statuses == ["Normal", "Review", "High priority"]


def test_bulk_audit_with_invalid_rows_and_csv_injection_protection(client_with_audit):
    df = make_raw_receipt_df(n_rows=40, include_invalid=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    resp = client_with_audit.post(
        "/api/v1/audit/bulk",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["total_rows"] == 40
    assert data["invalid_rows"] >= 4
    assert data["outside_range_rows"] >= 1
    assert data["scored_rows"] + data["unscored_rows"] == 40
    assert set(data["status_counts"].keys()) == {
        "Normal",
        "Review",
        "High priority",
        "Check data",
        "Outside range",
    }

    # Download generated CSV report and verify identifier preservation + formula neutralization
    dl_resp = client_with_audit.get(data["download_url"])
    assert dl_resp.status_code == 200
    assert "text/csv" in dl_resp.headers["content-type"]
    report = pd.read_csv(io.BytesIO(dl_resp.content))
    assert len(report) == 40
    assert "REC-000001" in set(report["receipt_id"].astype(str))
    # Formula injection string must be prefixed with leading single quote
    assert "'=CMD|' /C calc'!A0" in set(report["receipt_id"].astype(str))


def test_bulk_audit_direct_download_20000_rows(client_with_audit):
    df = make_raw_receipt_df(n_rows=20000, include_invalid=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    resp = client_with_audit.post(
        "/api/v1/audit/bulk?download=true",
        files={"file": ("big_20k.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    assert "text/csv" in resp.headers["content-type"]
    assert int(resp.headers["X-Total-Rows"]) == 20000
    assert int(resp.headers["X-Scored-Rows"]) > 18000
    assert float(resp.headers["X-Model-Coverage-Pct"]) > 90.0


def test_priority_queue_default_and_custom_budget(client_with_audit):
    df = make_raw_receipt_df(n_rows=300, include_invalid=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    # Default budget: floor(1% of 300) = 3
    resp_default = client_with_audit.post(
        "/api/v1/audit/priority",
        files={"file": ("queue.csv", csv_bytes, "text/csv")},
    )
    assert resp_default.status_code == 200
    data_default = resp_default.json()["data"]
    assert data_default["total_rows"] == 300
    assert data_default["budget_requested"] == 3
    assert data_default["returned_rows"] <= 3
    if len(data_default["queue"]) >= 2:
        assert data_default["queue"][0]["rank"] == 1
        assert data_default["queue"][0]["status"] in ("High priority", "Review")

    # Explicit budget = 2
    resp_custom = client_with_audit.post(
        "/api/v1/audit/priority?budget=2",
        files={"file": ("queue.csv", csv_bytes, "text/csv")},
    )
    assert resp_custom.status_code == 200
    assert resp_custom.json()["data"]["returned_rows"] <= 2
