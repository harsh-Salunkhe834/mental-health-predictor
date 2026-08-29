import os
import sys
import subprocess

def main():
    print("=" * 60)
    print("MindScore ML: Mental Health Score Prediction System")
    print("=" * 60)
    
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    
    # 1. Generate Dataset & Train Machine Learning Model
    print("\n[Step 1/3] Training Machine Learning Models & Evaluating Pipelines...")
    from model.train import train_and_evaluate_models
    train_and_evaluate_models()
    
    # 2. Generate Matplotlib and Seaborn Visualizations
    print("\n[Step 2/3] Generating Matplotlib & Seaborn Analytics Charts...")
    from eda.generate_charts import generate_all_eda_charts
    generate_all_eda_charts()
    
    # 3. Launch FastAPI Server
    print("\n[Step 3/3] Launching FastAPI Web Application...")
    print("Dashboard available at:  http://127.0.0.1:8000")
    print("Interactive API Docs at: http://127.0.0.1:8000/docs\n")
    
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

if __name__ == '__main__':
    main()
