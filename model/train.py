import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Ensure data exists
from data.generate_data import generate_mental_health_dataset

def train_and_evaluate_models():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    model_dir = os.path.join(base_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    csv_path = os.path.join(data_dir, 'mental_health_data.csv')
    if not os.path.exists(csv_path):
        print("Data not found, generating synthetic dataset...")
        df = generate_mental_health_dataset(n_samples=3000)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)
        
    print(f"Loaded dataset with {len(df)} records and {len(df.columns)} columns.")

    # Define Feature Sets
    numeric_features = [
        'age',
        'sleep_hours',
        'work_study_hours',
        'physical_activity_hr_wk',
        'screen_time_hr_day',
        'social_interaction_rating',
        'work_life_balance_rating',
        'stress_level',
        'mindfulness_min_day',
        'caffeine_intake_cups',
        'diet_quality_score'
    ]
    
    categorical_features = [
        'gender',
        'support_system_available'
    ]
    
    target = 'mental_health_score'
    
    X = df[numeric_features + categorical_features]
    y = df[target]
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Model candidates
    candidates = {
        'Gradient Boosting Regressor': GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            random_state=42
        ),
        'Random Forest Regressor': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=1
        ),
        'Ridge Linear Regression': Ridge(alpha=1.0)
    }
    
    results = {}
    best_name = None
    best_r2 = -float('inf')
    best_pipeline = None
    
    for name, regressor in candidates.items():
        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', regressor)
        ])
        
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        
        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        
        results[name] = {
            'r2_score': round(r2, 4),
            'mae': round(mae, 4),
            'rmse': round(rmse, 4)
        }
        
        print(f"\n--- {name} ---")
        print(f"R² Score: {r2:.4f}")
        print(f"MAE:      {mae:.4f}")
        print(f"RMSE:     {rmse:.4f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipe

    print(f"\n>> Best Model Selected: {best_name} (R² = {best_r2:.4f})")
    
    # Save the Best Pipeline
    model_save_path = os.path.join(model_dir, 'mental_health_model.joblib')
    joblib.dump(best_pipeline, model_save_path)
    print(f"Model saved to: {model_save_path}")
    
    # Feature Importances calculation
    feature_names = []
    # Numeric features
    feature_names.extend(numeric_features)
    # OneHot encoded features
    cat_encoder = best_pipeline.named_steps['preprocessor'].named_transformers_['cat']
    cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    feature_names.extend(cat_names)
    
    reg = best_pipeline.named_steps['regressor']
    if hasattr(reg, 'feature_importances_'):
        importances = reg.feature_importances_.tolist()
    elif hasattr(reg, 'coef_'):
        importances = np.abs(reg.coef_).tolist()
    else:
        importances = [1.0 / len(feature_names)] * len(feature_names)
        
    feature_importance_dict = {
        name: round(float(imp), 4) 
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    }
    
    # Save Metadata
    metrics_data = {
        'best_model_name': best_name,
        'metrics': results[best_name],
        'all_models_evaluated': results,
        'feature_names': feature_names,
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'feature_importances': feature_importance_dict,
        'dataset_sample_size': len(df)
    }
    
    metrics_path = os.path.join(model_dir, 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=4)
        
    print(f"Model metrics and feature importance saved to: {metrics_path}")
    return best_pipeline, metrics_data

if __name__ == '__main__':
    train_and_evaluate_models()
