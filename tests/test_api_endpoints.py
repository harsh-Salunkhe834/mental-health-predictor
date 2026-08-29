import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_endpoints():
    # 1. Test root page
    r = client.get("/")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    assert "MindScore" in r.text
    print("[PASSED] GET / renders HTML dashboard")

    # 2. Test Model Info
    r = client.get("/api/model-info")
    assert r.status_code == 200
    info = r.json()
    assert info["success"] is True
    assert "r2_score" in info["data"]["metrics"]
    print(f"[PASSED] GET /api/model-info returned model metrics (R2: {info['data']['metrics']['r2_score']})")

    # 3. Test Sample Profiles
    r = client.get("/api/sample-profiles")
    assert r.status_code == 200
    profiles = r.json()
    assert "overworked_tech" in profiles["profiles"]
    print("[PASSED] GET /api/sample-profiles returned 4 preset profiles")

    # 4. Test Predict API
    sample_payload = {
        "age": 25,
        "gender": "Male",
        "sleep_hours": 7.0,
        "work_study_hours": 8.0,
        "physical_activity_hr_wk": 3.0,
        "screen_time_hr_day": 4.0,
        "social_interaction_rating": 3,
        "work_life_balance_rating": 6,
        "stress_level": 5,
        "mindfulness_min_day": 10,
        "caffeine_intake_cups": 2,
        "diet_quality_score": 3,
        "support_system_available": "Yes"
    }
    r = client.post("/api/predict", json=sample_payload)
    assert r.status_code == 200
    res = r.json()
    assert res["success"] is True
    score = res["data"]["score"]
    category = res["data"]["category"]
    print(f"[PASSED] POST /api/predict executed successfully (Score: {score}, Category: {category})")

    # 5. Test Charts API
    r = client.get("/api/charts")
    assert r.status_code == 200
    charts = r.json()
    assert len(charts["charts"]) == 4
    print("[PASSED] GET /api/charts returned 4 EDA visualizations")

    print("\n[SUCCESS] ALL FASTAPI ENDPOINT TESTS PASSED!")

if __name__ == '__main__':
    test_endpoints()
