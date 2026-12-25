# 🧠 MindScore ML - Human Mental Health Score Prediction System

An end-to-end Machine Learning web application and REST API to predict, assess, and interpret human mental well-being scores based on lifestyle, occupational strain, sleep architecture, and psychological scaffolding.

---

## 🌟 Key Features

1. **Machine Learning Pipeline**:
   - Built with **Scikit-Learn**, **NumPy**, and **Pandas**.
   - Compares **Gradient Boosting Regressor**, **Random Forest Regressor**, and **Ridge Linear Regression**.
   - Computes evaluation metrics ($R^2$, RMSE, MAE) and extracts feature importances.
   - Saves production-ready pipelines with `StandardScaler` and `OneHotEncoder` via `joblib`.

2. **Exploratory Data Analysis & Visualizations**:
   - Automated chart generation using **Matplotlib** and **Seaborn**:
     - *Correlation Heatmap Matrix*
     - *Top 10 Feature Importances*
     - *Sleep Duration vs. Stress Level Interaction*
     - *Population Wellness Distribution & Risk Tiers*

3. **High-Performance REST API**:
   - Built with **FastAPI** & **Pydantic** for typed request validation.
   - Interactive OpenAPI Swagger documentation available at `/docs`.
   - Dynamic endpoints for real-time predictions, sample profiles, and model metrics.

4. **Modern Interactive Dashboard**:
   - Responsive, glassmorphism UI built with **HTML5**, **CSS3**, and **Vanilla JavaScript**.
   - Real-time animated circular gauge score display (0-100).
   - Protective factor attribution & strain indicator warnings.
   - Actionable personalized recommendations (sleep hygiene, digital detox, mindfulness).
   - Quick-load preset profiles (*Overworked Dev*, *Balanced Lifestyle*, *Stressed Student*, *Corporate Manager*).

---

## 📁 Project Structure

```
mental_health_predictor/
├── data/
│   ├── generate_data.py        # Realistic survey generator with clinical correlation logic
│   └── mental_health_data.csv  # Generated dataset (3,000 samples)
├── model/
│   ├── train.py                # ML Training pipeline & metric evaluation
│   ├── predictor.py            # Inference engine, classification, & recommendations
│   ├── mental_health_model.joblib # Serialized best ML pipeline
│   └── model_metrics.json      # Model performance statistics and feature importances
├── eda/
│   └── generate_charts.py      # Matplotlib & Seaborn visual analytics generator
├── static/
│   ├── css/
│   │   └── style.css           # Clean responsive UI design
│   ├── js/
│   │   └── app.js              # Live slider bindings, async API caller, gauge animations
│   └── plots/                  # Generated visual plots
├── templates/
│   └── index.html              # Frontend dashboard
├── app.py                      # FastAPI web server and REST API
├── requirements.txt            # Python dependencies
├── run.py                      # One-click startup runner
└── README.md                   # Documentation
```

---

## 🚀 Quick Start Guide

### 1. Run with Python
From the project directory:

```bash
python run.py
```

This single command will:
1. Generate the dataset in `data/` (if not already present).
2. Train all candidate ML models and save the best pipeline to `model/`.
3. Render all Matplotlib analytics charts to `static/plots/`.
4. Launch the FastAPI server at `http://127.0.0.1:8000`.

### 2. Access the Application
- **Interactive Web Dashboard**: [[http://127.0.0.1:8000](http://127.0.0.1:8000)](http://127.0.0.1:8050)
- **FastAPI OpenAPI Swagger Docs**: [[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)](http://127.0.0.1:8050/docs)

---

## 🔌 API Documentation

### Predict Endpoint: `POST /api/predict`

**Request Body (`application/json`):**
```json
{
  "age": 28,
  "gender": "Female",
  "sleep_hours": 7.5,
  "work_study_hours": 8.0,
  "physical_activity_hr_wk": 3.5,
  "screen_time_hr_day": 4.0,
  "social_interaction_rating": 4,
  "work_life_balance_rating": 7,
  "stress_level": 4,
  "mindfulness_min_day": 15,
  "caffeine_intake_cups": 2,
  "diet_quality_score": 4,
  "support_system_available": "Yes"
}
```

**Response (`200 OK`):**
```json
{
  "success": true,
  "data": {
    "score": 83.2,
    "category": "Thriving & Optimal",
    "badge_class": "badge-thriving",
    "color": "#10B981",
    "summary": "Excellent psychological well-being, resilient coping mechanisms, and healthy lifestyle balance.",
    "recommendations": [
      {
        "category": "General Maintenance",
        "icon": "fa-heart",
        "action": "Maintain your existing healthy routines, adequate hydration, and balanced nutrition."
      }
    ],
    "risk_factors": [],
    "positive_factors": [
      "Healthy sleep routine (7.5 hrs/night) supports neurological balance.",
      "Low perceived stress (4/10) aids cognitive calm.",
      "Active movement regimen (3.5 hrs/week) boosts dopamine and serotonin.",
      "Solid work-life balance (7/10) buffers occupational strain.",
      "Regular mindfulness practice (15 min/day) cultivates emotional resilience.",
      "Active support network provides vital emotional scaffolding."
    ]
  }
}
```

---

## 📊 Score Classification Tiers

| Score Range | Category | Color Indicator | Interpretation |
| :--- | :--- | :--- | :--- |
| **80 – 100** | **Thriving & Optimal** | 🟢 Emerald Green | High resilience, low chronic stress, balanced lifestyle |
| **65 – 79** | **Good Well-being** | 🔵 Ocean Blue | Positive mental state, manageable daily strain |
| **45 – 64** | **Moderate / At Risk** | 🟡 Amber Yellow | Elevated stress or fatigue markers; early intervention recommended |
| **0 – 44** | **High Distress / Critical** | 🔴 Coral Red | High burnout/distress risk; recovery & support strongly advised |
