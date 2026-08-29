import os
import json
from typing import Literal
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from model.predictor import MentalHealthPredictor

from fastapi.middleware.cors import CORSMiddleware

# Initialize application
app = FastAPI(
    title="Mental Health Score Prediction API",
    description="Machine Learning REST API for Human Mental Health Score Prediction and Wellness Analytics",
    version="1.0.0"
)

# Enable CORS for frontend clients (e.g. Live Server on port 5500, React, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

base_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(base_dir, 'static')
templates_dir = os.path.join(base_dir, 'templates')

os.makedirs(static_dir, exist_ok=True)
os.makedirs(templates_dir, exist_ok=True)

# Mount static directory
app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# Initialize Predictor
predictor = MentalHealthPredictor()

# Pydantic Input Schema
class MentalHealthInput(BaseModel):
    age: int = Field(28, ge=16, le=100, description="Age in years")
    gender: Literal["Female", "Male", "Non-Binary/Other"] = Field("Female", description="Gender identity")
    sleep_hours: float = Field(7.0, ge=2.0, le=14.0, description="Average sleep per night (hours)")
    work_study_hours: float = Field(8.0, ge=1.0, le=18.0, description="Work or study per day (hours)")
    physical_activity_hr_wk: float = Field(3.0, ge=0.0, le=30.0, description="Exercise/physical activity per week (hours)")
    screen_time_hr_day: float = Field(4.5, ge=0.0, le=18.0, description="Daily screen time outside work (hours)")
    social_interaction_rating: int = Field(3, ge=1, le=5, description="Frequency/satisfaction of social interactions (1-5)")
    work_life_balance_rating: int = Field(6, ge=1, le=10, description="Self-rated work-life balance (1-10)")
    stress_level: int = Field(5, ge=1, le=10, description="Self-rated daily stress (1-10)")
    mindfulness_min_day: int = Field(10, ge=0, le=120, description="Daily meditation/mindfulness practice (minutes)")
    caffeine_intake_cups: int = Field(2, ge=0, le=15, description="Daily coffee/tea/energy drink cups")
    diet_quality_score: int = Field(3, ge=1, le=5, description="Self-assessed nutritional balance (1-5)")
    support_system_available: Literal["Yes", "No"] = Field("Yes", description="Access to reliable emotional support")

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    """
    Renders the mental health dashboard.
    """
    metrics = predictor.metrics or {}
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"metrics": metrics}
    )

@app.post("/api/predict")
async def predict_mental_health(payload: MentalHealthInput):
    """
    Predicts mental health score and returns categorized insights & personalized recommendations.
    """
    try:
        data_dict = payload.model_dump()
        result = predictor.predict(data_dict)
        return JSONResponse(content={"success": True, "data": result})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/model-info")
async def get_model_info():
    """
    Returns model training metrics, R² score, RMSE, MAE, and feature importances.
    """
    metrics_path = os.path.join(base_dir, 'model', 'model_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            data = json.load(f)
        return JSONResponse(content={"success": True, "data": data})
    return JSONResponse(
        status_code=404, 
        content={"success": False, "message": "Model metrics not generated yet. Run train.py first."}
    )

@app.get("/api/sample-profiles")
async def get_sample_profiles():
    """
    Returns curated profiles for quick 1-click testing.
    """
    profiles = {
        "overworked_tech": {
            "name": "Overworked Tech Professional",
            "tag": "High Burnout Risk",
            "color": "#EF4444",
            "data": {
                "age": 29,
                "gender": "Male",
                "sleep_hours": 4.5,
                "work_study_hours": 12.0,
                "physical_activity_hr_wk": 0.5,
                "screen_time_hr_day": 8.0,
                "social_interaction_rating": 2,
                "work_life_balance_rating": 2,
                "stress_level": 9,
                "mindfulness_min_day": 0,
                "caffeine_intake_cups": 5,
                "diet_quality_score": 2,
                "support_system_available": "No"
            }
        },
        "balanced_lifestyle": {
            "name": "Mindful & Active Individual",
            "tag": "Optimal Wellness",
            "color": "#10B981",
            "data": {
                "age": 32,
                "gender": "Female",
                "sleep_hours": 8.0,
                "work_study_hours": 7.0,
                "physical_activity_hr_wk": 6.0,
                "screen_time_hr_day": 2.5,
                "social_interaction_rating": 5,
                "work_life_balance_rating": 9,
                "stress_level": 3,
                "mindfulness_min_day": 25,
                "caffeine_intake_cups": 1,
                "diet_quality_score": 5,
                "support_system_available": "Yes"
            }
        },
        "stressed_student": {
            "name": "College Student in Exam Season",
            "tag": "Moderate / At Risk",
            "color": "#F59E0B",
            "data": {
                "age": 21,
                "gender": "Non-Binary/Other",
                "sleep_hours": 5.5,
                "work_study_hours": 10.0,
                "physical_activity_hr_wk": 1.5,
                "screen_time_hr_day": 6.5,
                "social_interaction_rating": 3,
                "work_life_balance_rating": 4,
                "stress_level": 8,
                "mindfulness_min_day": 5,
                "caffeine_intake_cups": 3,
                "diet_quality_score": 3,
                "support_system_available": "Yes"
            }
        },
        "corporate_manager": {
            "name": "Corporate Manager",
            "tag": "Good Well-being",
            "color": "#3B82F6",
            "data": {
                "age": 44,
                "gender": "Female",
                "sleep_hours": 7.2,
                "work_study_hours": 8.5,
                "physical_activity_hr_wk": 3.5,
                "screen_time_hr_day": 3.8,
                "social_interaction_rating": 4,
                "work_life_balance_rating": 7,
                "stress_level": 5,
                "mindfulness_min_day": 10,
                "caffeine_intake_cups": 2,
                "diet_quality_score": 4,
                "support_system_available": "Yes"
            }
        }
    }
    return JSONResponse(content={"success": True, "profiles": profiles})

@app.get("/api/charts")
async def get_charts_list():
    """
    Returns list of available Matplotlib EDA visualizations.
    """
    charts = [
        {
            "id": "correlation",
            "title": "Lifestyle Correlation Matrix",
            "desc": "Heatmap illustrating inter-feature relationships and correlation with mental health score.",
            "url": "/static/plots/correlation_heatmap.png"
        },
        {
            "id": "importance",
            "title": "Machine Learning Feature Importance",
            "desc": "Top 10 most influential predictors driving model predictions.",
            "url": "/static/plots/feature_importance.png"
        },
        {
            "id": "sleep_stress",
            "title": "Sleep vs. Stress Dynamics",
            "desc": "Cross-analysis of nightly sleep and perceived stress on predicted wellness.",
            "url": "/static/plots/sleep_vs_stress.png"
        },
        {
            "id": "distribution",
            "title": "Population Score Distribution",
            "desc": "Distribution of scores across population wellness tiers.",
            "url": "/static/plots/score_distribution.png"
        }
    ]
    return JSONResponse(content={"success": True, "charts": charts})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
