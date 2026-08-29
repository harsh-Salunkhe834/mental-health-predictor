import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless server rendering
import matplotlib.pyplot as plt
import seaborn as sns

def generate_all_eda_charts():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'mental_health_data.csv')
    plots_dir = os.path.join(base_dir, 'static', 'plots')
    metrics_path = os.path.join(base_dir, 'model', 'model_metrics.json')
    
    os.makedirs(plots_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        from data.generate_data import generate_mental_health_dataset
        df = generate_mental_health_dataset(n_samples=3000)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    # Style settings
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.sans-serif': 'Helvetica, Arial, sans-serif',
        'font.family': 'sans-serif',
        'figure.dpi': 150,
        'savefig.bbox': 'tight'
    })

    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=1.0,
        vmin=-1.0,
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=.8,
        cbar_kws={"shrink": .8}
    )
    plt.title("Correlation Matrix of Health & Lifestyle Attributes", fontsize=14, fontweight='bold', pad=15)
    heatmap_path = os.path.join(plots_dir, 'correlation_heatmap.png')
    plt.savefig(heatmap_path)
    plt.close()
    print(f"Saved: {heatmap_path}")

    # 2. Feature Importance Chart
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
            fi = metrics.get('feature_importances', {})
            
        features = list(fi.keys())[:10]  # top 10
        scores = [fi[k] for k in features][:10]
        
        # Clean labels
        clean_labels = [f.replace('_', ' ').title() for f in features]
        
        plt.figure(figsize=(9, 5.5))
        colors = sns.color_palette("mako", len(features))
        
        bars = plt.barh(clean_labels[::-1], scores[::-1], color=colors, edgecolor='none', height=0.65)
        plt.xlabel("Relative Importance Score", fontsize=11, fontweight='bold')
        plt.title(f"Top 10 Feature Importances ({metrics.get('best_model_name', 'ML Model')})", fontsize=13, fontweight='bold', pad=12)
        
        # Value annotations
        for bar in bars:
            plt.text(
                bar.get_width() + 0.005,
                bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.3f}",
                va='center',
                ha='left',
                fontsize=9,
                color='#333333'
            )
            
        plt.xlim(0, max(scores) * 1.18)
        fi_path = os.path.join(plots_dir, 'feature_importance.png')
        plt.savefig(fi_path)
        plt.close()
        print(f"Saved: {fi_path}")

    # 3. Sleep vs. Stress vs. Mental Health Score (Scatter & Density)
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df['sleep_hours'],
        df['stress_level'],
        c=df['mental_health_score'],
        cmap='viridis',
        alpha=0.6,
        edgecolors='none',
        s=35
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Predicted Mental Health Score (0-100)', fontsize=10, fontweight='bold')
    
    plt.title("Interaction: Sleep Duration vs. Perceived Stress Level", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Sleep Duration (Hours / Night)", fontsize=11, fontweight='bold')
    plt.ylabel("Self-Reported Stress Level (1 - 10)", fontsize=11, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    sleep_stress_path = os.path.join(plots_dir, 'sleep_vs_stress.png')
    plt.savefig(sleep_stress_path)
    plt.close()
    print(f"Saved: {sleep_stress_path}")

    # 4. Mental Health Score Distribution with Wellness Tiers
    plt.figure(figsize=(9, 5.5))
    sns.histplot(df['mental_health_score'], kde=True, color='#4F46E5', bins=30, alpha=0.45)
    
    plt.axvline(45, color='#EF4444', linestyle='--', linewidth=1.8, label='Critical / High Distress (<45)')
    plt.axvline(65, color='#F59E0B', linestyle='--', linewidth=1.8, label='Moderate / At Risk (45-64)')
    plt.axvline(80, color='#10B981', linestyle='--', linewidth=1.8, label='Thriving / Optimal (≥80)')
    
    plt.title("Population Distribution of Mental Health Wellness Scores", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Mental Health Score (0 - 100)", fontsize=11, fontweight='bold')
    plt.ylabel("Frequency", fontsize=11, fontweight='bold')
    plt.legend(loc='upper left', frameon=True)
    
    dist_path = os.path.join(plots_dir, 'score_distribution.png')
    plt.savefig(dist_path)
    plt.close()
    print(f"Saved: {dist_path}")

if __name__ == '__main__':
    generate_all_eda_charts()
