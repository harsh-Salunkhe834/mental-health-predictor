import numpy as np
import pandas as pd
import os

def generate_mental_health_dataset(n_samples=3000, random_state=42):
    """
    Generates a realistic mental health survey dataset with realistic correlations
    based on occupational and clinical psychological metrics.
    """
    np.random.seed(random_state)
    
    # Demographic features
    age = np.random.randint(18, 65, size=n_samples)
    gender = np.random.choice(['Female', 'Male', 'Non-Binary/Other'], size=n_samples, p=[0.49, 0.47, 0.04])
    
    # Lifestyle and Behavioral Features
    # Sleep hours: Normal dist around 6.8 hours, clipped between 3 and 12
    sleep_hours = np.clip(np.random.normal(loc=6.8, scale=1.4, size=n_samples), 3.0, 11.5)
    
    # Work / Study hours per day: Normal around 8.0, clipped between 2 and 16
    work_study_hours = np.clip(np.random.normal(loc=8.2, scale=2.1, size=n_samples), 2.0, 15.0)
    
    # Physical activity (hours per week): Exponential/gamma skewed
    physical_activity_hr_wk = np.clip(np.random.gamma(shape=2.0, scale=1.5, size=n_samples), 0.0, 20.0)
    
    # Screen time outside work (hours per day)
    screen_time_hr_day = np.clip(np.random.normal(loc=4.8, scale=2.0, size=n_samples), 0.5, 14.0)
    
    # Social interaction rating (1 to 5 scale)
    social_interaction_rating = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.12, 0.22, 0.34, 0.22, 0.10])
    
    # Work-life balance rating (1 to 10 scale)
    # Negatively correlated with work hours
    wlb_base = 9.0 - (work_study_hours * 0.45) + np.random.normal(0, 1.2, size=n_samples)
    work_life_balance_rating = np.clip(np.round(wlb_base), 1, 10).astype(int)
    
    # Self-reported stress level (1 to 10 scale)
    # Higher with high work, low sleep, low wlb
    stress_base = (
        (work_study_hours * 0.4) 
        - (sleep_hours * 0.5) 
        - (work_life_balance_rating * 0.3)
        + (screen_time_hr_day * 0.2)
        - (physical_activity_hr_wk * 0.15)
        + 5.5 + np.random.normal(0, 1.0, size=n_samples)
    )
    stress_level = np.clip(np.round(stress_base), 1, 10).astype(int)
    
    # Mindfulness / Meditation (minutes per day)
    mindfulness_min_day = np.random.choice(
        [0, 5, 10, 15, 20, 30, 45, 60],
        size=n_samples,
        p=[0.45, 0.15, 0.15, 0.10, 0.07, 0.04, 0.02, 0.02]
    )
    
    # Daily caffeine intake (cups of coffee/tea)
    caffeine_intake_cups = np.clip(np.random.poisson(lam=2.2, size=n_samples), 0, 8)
    
    # Diet quality score (1 to 5 scale)
    diet_quality_score = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.10, 0.25, 0.35, 0.20, 0.10])
    
    # Support system available (Yes / No)
    support_system_available = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.68, 0.32])
    support_bonus = np.where(support_system_available == 'Yes', 6.0, -4.0)
    
    # Target Formula Calculation: Mental Health Score (0 - 100)
    # Clinical weights derived from multidimensional wellness indexes
    raw_score = (
        50.0                                          # baseline
        + (sleep_hours - 7.0) * 4.2                  # Optimal ~7-8 hrs
        - (stress_level - 5.0) * 4.8                 # High stress penalizes heavily
        + (work_life_balance_rating - 5.0) * 2.8     # Work-life balance boost
        + (physical_activity_hr_wk * 1.1)            # Exercise bonus
        - (screen_time_hr_day * 1.3)                 # Screen fatigue penalty
        + (social_interaction_rating * 2.5)          # Social connection boost
        + (mindfulness_min_day * 0.18)               # Meditation buffer
        + (diet_quality_score * 2.0)                 # Nutrition bonus
        - np.maximum(0, caffeine_intake_cups - 3) * 1.8 # Excess caffeine penalty
        + support_bonus                              # Strong support network
        + np.random.normal(0, 3.2, size=n_samples)   # Individual variance / noise
    )
    
    # Clip between 5 and 98 to keep realistic boundaries
    mental_health_score = np.clip(np.round(raw_score, 1), 5.0, 98.0)
    
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'sleep_hours': np.round(sleep_hours, 1),
        'work_study_hours': np.round(work_study_hours, 1),
        'physical_activity_hr_wk': np.round(physical_activity_hr_wk, 1),
        'screen_time_hr_day': np.round(screen_time_hr_day, 1),
        'social_interaction_rating': social_interaction_rating,
        'work_life_balance_rating': work_life_balance_rating,
        'stress_level': stress_level,
        'mindfulness_min_day': mindfulness_min_day,
        'caffeine_intake_cups': caffeine_intake_cups,
        'diet_quality_score': diet_quality_score,
        'support_system_available': support_system_available,
        'mental_health_score': mental_health_score
    })
    
    return df

if __name__ == '__main__':
    data_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(data_dir, exist_ok=True)
    output_path = os.path.join(data_dir, 'mental_health_data.csv')
    df = generate_mental_health_dataset(n_samples=3000)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully at: {output_path}")
    print(f"Shape: {df.shape}")
    print("\nSummary Statistics:")
    print(df[['sleep_hours', 'work_study_hours', 'stress_level', 'mental_health_score']].describe())
