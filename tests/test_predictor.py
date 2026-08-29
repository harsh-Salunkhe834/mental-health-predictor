import sys
import os

# Add root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.predictor import MentalHealthPredictor

def test_inference():
    predictor = MentalHealthPredictor()
    assert predictor.is_ready(), "Model should be loaded and ready"
    
    # Test case 1: Healthy balanced profile
    healthy_input = {
        "age": 30,
        "gender": "Female",
        "sleep_hours": 8.0,
        "work_study_hours": 7.0,
        "physical_activity_hr_wk": 5.0,
        "screen_time_hr_day": 2.5,
        "social_interaction_rating": 5,
        "work_life_balance_rating": 9,
        "stress_level": 2,
        "mindfulness_min_day": 20,
        "caffeine_intake_cups": 1,
        "diet_quality_score": 5,
        "support_system_available": "Yes"
    }
    
    res_healthy = predictor.predict(healthy_input)
    print("Healthy Profile Result:", res_healthy["score"], res_healthy["category"])
    assert res_healthy["score"] >= 70, f"Expected high score for healthy profile, got {res_healthy['score']}"
    assert "Thriving" in res_healthy["category"] or "Good" in res_healthy["category"]
    
    # Test case 2: High distress profile
    distressed_input = {
        "age": 28,
        "gender": "Male",
        "sleep_hours": 4.0,
        "work_study_hours": 13.0,
        "physical_activity_hr_wk": 0.0,
        "screen_time_hr_day": 9.0,
        "social_interaction_rating": 1,
        "work_life_balance_rating": 1,
        "stress_level": 10,
        "mindfulness_min_day": 0,
        "caffeine_intake_cups": 6,
        "diet_quality_score": 1,
        "support_system_available": "No"
    }
    
    res_distressed = predictor.predict(distressed_input)
    print("Distressed Profile Result:", res_distressed["score"], res_distressed["category"])
    assert res_distressed["score"] <= 45, f"Expected low score for distressed profile, got {res_distressed['score']}"
    assert len(res_distressed["risk_factors"]) > 0
    assert len(res_distressed["recommendations"]) > 0

    print("\n[PASSED] All Predictor Automated Tests Passed Successfully!")

if __name__ == '__main__':
    test_inference()
