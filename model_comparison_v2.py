"""
model_comparison_v2.py
======================
Air Pollution Monitoring System - Alternative Model Comparison Visualization

This script generates a grouped bar chart with metrics on X-axis and models grouped
by metric. Each model is represented by a distinctive color:
- Decision Tree: Blue
- Random Forest: Orange  
- ANN: Green
- CNN: Red

The chart is designed for academic reports with professional styling.

Run: python model_comparison_v2.py
Output: visualizations/model_comparison_chart.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def calculate_metrics(cm):
    """
    Calculate Accuracy, Precision (macro), Recall (macro), and F1-score (macro)
    from a 4x4 confusion matrix using mathematical formulas.
    
    Args:
        cm (array-like): 4x4 confusion matrix
        
    Returns:
        dict: Dictionary containing 'Accuracy', 'Precision', 'Recall', 'F1-score'
    """
    cm = np.array(cm, dtype=np.float64)
    num_classes = cm.shape[0]
    total_samples = np.sum(cm)

    # Overall accuracy
    accuracy = np.sum(np.diag(cm)) / total_samples

    precisions = []
    recalls = []
    f1_scores = []

    # Per-class metrics
    for i in range(num_classes):
        TP = cm[i, i]
        FP = np.sum(cm[:, i]) - TP
        FN = np.sum(cm[i, :]) - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        'Accuracy': accuracy,
        'Precision': np.mean(precisions),
        'Recall': np.mean(recalls),
        'F1-score': np.mean(f1_scores)
    }


def load_confusion_matrix(filename):
    """Load confusion matrix from numpy file."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(base_dir, "../confusion_matrices", filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Confusion matrix file not found: {filepath}"
        )
    return np.load(filepath)


def create_metrics_based_chart(df_comparison):
    """
    Create grouped bar chart with metrics on X-axis and models as groups.
    
    Args:
        df_comparison (pd.DataFrame): DataFrame with models and metrics
        
    Returns:
        matplotlib.figure.Figure: The figure object
    """
    # Extract data
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
    models = df_comparison['Model'].values
    
    # Model colors (as specified)
    model_colors = {
        'Decision Tree': '#1f77b4',  # Blue
        'Random Forest': '#ff7f0e',  # Orange
        'ANN': '#2ca02c',            # Green
        'CNN': '#d62728'             # Red
    }
    
    # Create figure with professional size
    fig, ax = plt.subplots(figsize=(13, 7))
    
    # X positions for metrics
    x = np.arange(len(metrics))
    width = 0.2  # Width of each bar
    
    # Plot bars for each model
    for idx, model in enumerate(models):
        values = [
            df_comparison[df_comparison['Model'] == model]['Accuracy'].values[0],
            df_comparison[df_comparison['Model'] == model]['Precision'].values[0],
            df_comparison[df_comparison['Model'] == model]['Recall'].values[0],
            df_comparison[df_comparison['Model'] == model]['F1-score'].values[0]
        ]
        
        # Calculate x position offset for this model
        offset = (idx - 1.5) * width
        
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=model,
            color=model_colors[model],
            edgecolor='black',
            linewidth=0.7,
            alpha=0.85
        )
    
    # Configure axes
    ax.set_xlabel('Evaluation Metrics', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    
    # Set Y-axis limits
    ax.set_ylim([0, 1.1])
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_yticklabels([f'{y:.1f}' for y in np.arange(0, 1.1, 0.1)], fontsize=10)
    
    # Add grid
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.7)
    ax.set_axisbelow(True)
    
    # Configure legend (no title in graph as per requirements)
    ax.legend(
        loc='lower right',
        fontsize=11,
        framealpha=0.95,
        edgecolor='black',
        fancybox=True,
        shadow=True
    )
    
    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    plt.tight_layout()
    
    return fig


def main():
    """Main execution function."""
    print("\n" + "="*80)
    print("  MODEL PERFORMANCE COMPARISON - METRICS BASED VIEW")
    print("="*80 + "\n")
    
    # Load confusion matrices
    print("Loading confusion matrices...")
    dt_cm = load_confusion_matrix('dt_confusion_matrix.npy')
    rf_cm = load_confusion_matrix('rf_confusion_matrix.npy')
    ann_cm = load_confusion_matrix('ann_confusion_matrix.npy')
    cnn_cm = load_confusion_matrix('cnn_confusion_matrix.npy')
    print("[OK] Confusion matrices loaded\n")
    
    # Calculate metrics
    print("Calculating metrics...")
    results = {
        'Decision Tree': calculate_metrics(dt_cm),
        'Random Forest': calculate_metrics(rf_cm),
        'ANN': calculate_metrics(ann_cm),
        'CNN': calculate_metrics(cnn_cm)
    }
    print("[OK] Metrics calculated\n")
    
    # Build DataFrame
    comparison_data = {
        'Model': [],
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'F1-score': []
    }
    
    for model_name, metrics in results.items():
        comparison_data['Model'].append(model_name)
        comparison_data['Accuracy'].append(metrics['Accuracy'])
        comparison_data['Precision'].append(metrics['Precision'])
        comparison_data['Recall'].append(metrics['Recall'])
        comparison_data['F1-score'].append(metrics['F1-score'])
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Display metrics
    print("PERFORMANCE METRICS")
    print("-" * 80)
    print(df_comparison.to_string(index=False))
    print("-" * 80 + "\n")
    
    # Generate chart
    print("Generating grouped bar chart (metrics-based)...")
    fig = create_metrics_based_chart(df_comparison)
    
    # Save chart
    base_dir = os.path.dirname(os.path.abspath(__file__))
    viz_dir = os.path.join(base_dir, "../visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    
    output_path = os.path.join(viz_dir, "model_comparison_chart.png")
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"[OK] Chart saved: {output_path}")
    print(f"     DPI: 300")
    print(f"     Format: PNG\n")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
