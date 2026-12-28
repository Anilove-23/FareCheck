"""System, model metadata, auth, rate limiting, and error handling tests."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_root_endpoint(client_no_audit):
    resp = client_no_audit.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "FareCheck API"
    assert body["status"] == "running"
    assert body["docs_url"] == "/docs"
    assert "X-Request-ID" in resp.headers
    assert "X-Process-Time-Ms" in resp.headers


def test_health_degraded_when_audit_missing(client_no_audit):
    resp = client_no_audit.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["model"]["available"] is True
    assert body["audit_engine"]["available"] is False
    assert body["audit_engine"]["reason"]


def test_health_healthy_when_audit_available(client_with_audit):
    resp = client_with_audit.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model"]["available"] is True
    assert body["audit_engine"]["available"] is True


def test_health_unhealthy_when_model_missing(client_missing_model):
    resp = client_missing_model.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "unhealthy"
    assert body["model"]["available"] is False

    # Model-dependent endpoints return clean 503 JSON error
    info_resp = client_missing_model.get("/api/v1/model/info")
    assert info_resp.status_code == 503
    assert info_resp.json()["success"] is False
    assert info_resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    pred_resp = client_missing_model.post(
        "/api/v1/predict",
        json={
            "pickup": "2019-04-03 12:00:00",
            "dropoff": "2019-04-03 12:18:00",
            "distance": 3.0,
            "passengers": 1,
            "tolls": 0,
            "pickup_borough": "Manhattan",
            "dropoff_borough": "Manhattan",
        },
    )
    assert pred_resp.status_code == 503
    assert pred_resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_model_info_returns_verified_metadata(client_no_audit):
    resp = client_no_audit.get("/api/v1/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    data = body["data"]
    assert data["estimator_class"] == "Ridge"
    assert data["polynomial_degree"] == 4
    assert data["ridge_alpha"] == 0.1
    assert data["input_feature_count"] == 25
    assert data["transformed_feature_count"] == 37
    assert len(data["expected_features"]) == 25
    assert data["has_billing_leakage"] is False
    assert data["uses_tolls"] is True
    assert "Staten Island" not in data["supported_pickup_boroughs"]
    assert "Staten Island" in data["supported_dropoff_boroughs"]


def test_optional_api_key_authentication(tmp_path):
    settings = Settings(
        model_path="pipeline.pkl",
        audit_engine_path=str(tmp_path / "missing.pkl"),
        api_key="super-secret-test-key",
        rate_limit_enabled=False,
    )
    with TestClient(create_app(settings)) as client:
        # Public endpoints remain accessible
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200

        # Protected endpoints require valid X-API-Key
        assert client.get("/api/v1/model/info").status_code == 401
        assert client.get("/api/v1/model/info", headers={"X-API-Key": "wrong"}).status_code == 401
        assert (
            client.get("/api/v1/model/info", headers={"X-API-Key": "super-secret-test-key"}).status_code
            == 200
        )


def test_rate_limiting(tmp_path):
    settings = Settings(
        model_path="pipeline.pkl",
        audit_engine_path=str(tmp_path / "missing.pkl"),
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/model/info").status_code == 200
        assert client.get("/api/v1/model/info").status_code == 200
        limited = client.get("/api/v1/model/info")
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert "Retry-After" in limited.headers
        # Health stays exempt from rate limiting
        assert client.get("/health").status_code == 200


def test_rejects_uploaded_pickle_file(client_no_audit):
    fake_pkl = b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01."
    resp = client_no_audit.post(
        "/api/v1/evaluate",
        files={"file": ("evil.pkl", fake_pkl, "application/octet-stream")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "FORBIDDEN_FILE_TYPE"

    resp_renamed = client_no_audit.post(
        "/api/v1/evaluate",
        files={"file": ("disguised.csv", fake_pkl, "text/csv")},
    )
    assert resp_renamed.status_code == 422
    assert resp_renamed.json()["error"]["code"] == "FORBIDDEN_FILE_CONTENT"


def test_frontend_ui_and_favicon_routes(client_no_audit):
    fav = client_no_audit.get("/favicon.ico")
    assert fav.status_code == 204

    ui_redir = client_no_audit.get("/ui", follow_redirects=False)
    assert ui_redir.status_code == 307
    assert ui_redir.headers["location"] == "/ui/"

    html = client_no_audit.get("/ui/")
    assert html.status_code == 200
    assert "text/html" in html.headers["content-type"]
    assert "FareCheck" in html.text

    css = client_no_audit.get("/ui/styles.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]

    js = client_no_audit.get("/ui/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
