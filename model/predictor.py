import os
import json
import joblib
import pandas as pd
import numpy as np

class MentalHealthPredictor:
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.join(base_dir, 'model', 'mental_health_model.joblib')
        self.metrics_path = os.path.join(base_dir, 'model', 'model_metrics.json')
        self.pipeline = None
        self.metrics = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            self.pipeline = joblib.load(self.model_path)
        if os.path.exists(self.metrics_path):
            with open(self.metrics_path, 'r') as f:
                self.metrics = json.load(f)

    def is_ready(self):
        return self.pipeline is not None

    def categorize_score(self, score: float):
        """
        Categorizes score into clinical/wellness tiers.
        """
        if score >= 80.0:
            return {
                "category": "Thriving & Optimal",
                "badge_class": "badge-thriving",
                "color": "#10B981", # Emerald green
                "summary": "Excellent psychological well-being, resilient coping mechanisms, and healthy lifestyle balance."
            }
        elif score >= 65.0:
            return {
                "category": "Good Well-being",
                "badge_class": "badge-good",
                "color": "#3B82F6", # Blue
                "summary": "Positive mental state with manageable daily stress and generally sustainable habits."
            }
        elif score >= 45.0:
            return {
                "category": "Moderate / At Risk",
                "badge_class": "badge-moderate",
                "color": "#F59E0B", # Amber
                "summary": "Elevated fatigue or stress markers detected. Targeted lifestyle adjustments recommended to prevent burnout."
            }
        else:
            return {
                "category": "High Distress / Critical",
                "badge_class": "badge-critical",
                "color": "#EF4444", # Red
                "summary": "High risk of chronic stress, severe fatigue, or burnout. Prioritizing rest and seeking support is strongly advised."
            }

    def generate_recommendations(self, data: dict, score: float):
        """
        Generates targeted actionable advice based on key input flags.
        """
        recommendations = []
        positive_factors = []
        risk_factors = []

        # Sleep
        sleep = data.get('sleep_hours', 7.0)
        if sleep < 6.5:
            risk_factors.append(f"Sleep deficiency ({sleep} hrs/night): Impairs cognitive recovery and emotional regulation.")
            recommendations.append({
                "category": "Sleep Hygiene",
                "icon": "fa-moon",
                "action": f"Aim for at least 7.5 - 8 hours of restorative sleep. Reduce blue light exposure 45 mins before bedtime."
            })
        elif sleep >= 7.5:
            positive_factors.append(f"Healthy sleep routine ({sleep} hrs/night) supports neurological balance.")

        # Stress
        stress = data.get('stress_level', 5)
        if stress >= 7:
            risk_factors.append(f"High subjective stress ({stress}/10): Triggers cortisol overload.")
            recommendations.append({
                "category": "Stress Reduction",
                "icon": "fa-spa",
                "action": "Integrate structured micro-breaks during working hours and practice box breathing (4-4-4-4)."
            })
        elif stress <= 4:
            positive_factors.append(f"Low perceived stress ({stress}/10) aids cognitive calm.")

        # Physical activity
        phys = data.get('physical_activity_hr_wk', 2.0)
        if phys < 2.5:
            risk_factors.append(f"Low physical activity ({phys} hrs/week): Reduces endorphin and neurotrophic factor synthesis.")
            recommendations.append({
                "category": "Physical Movement",
                "icon": "fa-running",
                "action": "Incorporate at least 150 minutes of moderate aerobic activity or 30 minutes of brisk daily walking."
            })
        else:
            positive_factors.append(f"Active movement regimen ({phys} hrs/week) boosts dopamine and serotonin.")

        # Work-Life Balance
        wlb = data.get('work_life_balance_rating', 5)
        work_hours = data.get('work_study_hours', 8.0)
        if wlb <= 4 or work_hours > 9.5:
            risk_factors.append(f"Demanding schedule ({work_hours} hrs/day, WLB: {wlb}/10): Escalates burnout probability.")
            recommendations.append({
                "category": "Work-Life Boundaries",
                "icon": "fa-briefcase",
                "action": "Set strict non-working cutoff hours and protect uninterrupted personal recovery time."
            })
        elif wlb >= 7:
            positive_factors.append(f"Solid work-life balance ({wlb}/10) buffers occupational strain.")

        # Screen time
        screen = data.get('screen_time_hr_day', 4.0)
        if screen >= 6.5:
            risk_factors.append(f"Excessive daily screen exposure ({screen} hrs/day): Increases sensory fatigue.")
            recommendations.append({
                "category": "Digital Detox",
                "icon": "fa-mobile-alt",
                "action": "Establish a 20-20-20 rule for eye strain and dedicate 1 hour of zero screen-time every evening."
            })

        # Mindfulness
        mind = data.get('mindfulness_min_day', 0)
        if mind == 0:
            recommendations.append({
                "category": "Mindfulness",
                "icon": "fa-brain",
                "action": "Start with 5–10 minutes of guided meditation or journaling per day to build mental clarity."
            })
        elif mind >= 15:
            positive_factors.append(f"Regular mindfulness practice ({mind} min/day) cultivates emotional resilience.")

        # Support System
        support = data.get('support_system_available', 'Yes')
        if support == 'No':
            risk_factors.append("Limited social or emotional support network detected.")
            recommendations.append({
                "category": "Social Connection",
                "icon": "fa-users",
                "action": "Reach out to supportive peers, community groups, or consult professional counseling resources."
            })
        else:
            positive_factors.append("Active support network provides vital emotional scaffolding.")

        # Caffeine
        caffeine = data.get('caffeine_intake_cups', 2)
        if caffeine >= 5:
            risk_factors.append(f"High caffeine intake ({caffeine} cups/day): May exacerbate anxiety and sleep fragmentation.")
            recommendations.append({
                "category": "Caffeine Moderation",
                "icon": "fa-mug-hot",
                "action": "Gradually taper caffeine to 1–2 cups per day and avoid caffeine intake after 2:00 PM."
            })

        # Default fallback recommendation if none triggered
        if not recommendations:
            recommendations.append({
                "category": "General Maintenance",
                "icon": "fa-heart",
                "action": "Maintain your existing healthy routines, adequate hydration, and balanced nutrition."
            })

        return {
            "recommendations": recommendations,
            "risk_factors": risk_factors,
            "positive_factors": positive_factors
        }

    def predict(self, input_data: dict):
        """
        Executes prediction on input dictionary.
        """
        if not self.pipeline:
            self._load_model()
            if not self.pipeline:
                raise RuntimeError("Model is not trained or loaded yet. Run training script first.")

        # Prepare DataFrame
        df_input = pd.DataFrame([input_data])
        
        # Predict
        predicted_score = float(self.pipeline.predict(df_input)[0])
        predicted_score = round(max(5.0, min(98.0, predicted_score)), 1)
        
        category_info = self.categorize_score(predicted_score)
        insights = self.generate_recommendations(input_data, predicted_score)
        
        return {
            "score": predicted_score,
            "category": category_info["category"],
            "badge_class": category_info["badge_class"],
            "color": category_info["color"],
            "summary": category_info["summary"],
            "recommendations": insights["recommendations"],
            "risk_factors": insights["risk_factors"],
            "positive_factors": insights["positive_factors"],
            "input_echo": input_data
        }
