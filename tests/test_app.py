import math

import pytest

import app as fmr_app


def test_allowed_file():
    assert fmr_app.allowed_file("pothole.jpg") is True
    assert fmr_app.allowed_file("road.PNG") is True
    assert fmr_app.allowed_file("clip.mp4") is False
    assert fmr_app.allowed_file("no_extension") is False


def test_calculate_distance_zero_and_known_offset():
    assert fmr_app.calculate_distance(28.6139, 77.2090, 28.6139, 77.2090) == pytest.approx(0.0)
    # 1 degree of latitude is ~111.195 km
    dist = fmr_app.calculate_distance(0.0, 0.0, 1.0, 0.0)
    assert math.isclose(dist, 111194.9, rel_tol=1e-3)


def test_home_route_renders():
    client = fmr_app.app.test_client()
    response = client.get("/")
    assert response.status_code == 200


def test_trigger_ai_agent_requires_admin_session():
    client = fmr_app.app.test_client()
    response = client.post("/trigger_ai_agent")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_predict_bridge_invalid_input_returns_400():
    client = fmr_app.app.test_client()
    response = client.post("/predict-bridge", data={"age": "not-an-int"})
    assert response.status_code == 400


def test_predict_bridge_valid_prediction():
    client = fmr_app.app.test_client()
    _, _, le_mat, le_maint, le_env, le_cracks = fmr_app.get_bridge_artifacts()
    response = client.post(
        "/predict-bridge",
        data={
            "age": "15",
            "material": le_mat.classes_[0],
            "span_length": "120.5",
            "traffic_load": "2500",
            "maintenance_level": le_maint.classes_[0],
            "environmental_conditions": le_env.classes_[0],
            "cracks_detected": le_cracks.classes_[0],
            "corrosion_level": "2",
        },
    )
    assert response.status_code == 200
    assert b"years" in response.data


def test_submit_complaint_rejects_invalid_coordinates(monkeypatch):
    class FakeCollection:
        def find(self):
            return []

    monkeypatch.setattr(fmr_app, "get_collections", lambda: (None, FakeCollection(), None))

    client = fmr_app.app.test_client()
    with client.session_transaction() as sess:
        sess["user"] = "citizen@example.com"

    response = client.post(
        "/submit_complaint",
        data={
            "description": "Large pothole",
            "contact": "9999999999",
            "latitude": "invalid",
            "longitude": "77.2",
        },
    )
    assert response.status_code == 400
