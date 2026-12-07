from fastapi.testclient import TestClient
from api import app
client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200

def test_invalid_api_packet_loss():
    record = {
      "concurrent_sessions": 500, "uplink_utilization": 75,
      "available_capacity": 500, "packet_loss": 9,
      "background_traffic": 120, "access_point_load": 60,
      "redundancy_available": 1, "exam_session": 1
    }
    response = client.post("/predict", json=[record])
    assert response.status_code == 422
