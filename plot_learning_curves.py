"""
Plot Learning Curves for Air Pollution Monitoring System Models
Author: ML Engineer
Description: Creates comparative learning curves for Decision Tree, Random Forest, ANN, and CNN models
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(
    epochs,
    decision_tree_train_loss,
    random_forest_train_loss,
    ann_train_loss,
    cnn_train_loss,
    decision_tree_val_loss,
    random_forest_val_loss,
    ann_val_loss,
    cnn_val_loss,
    save_dir="."
):
    """
    Plot training and validation loss curves for all models.
    
    Parameters:
    -----------
    epochs : list or array
        Epoch numbers (e.g., range(1, num_epochs + 1))
    decision_tree_train_loss : list or array
        Training loss values for Decision Tree model
    random_forest_train_loss : list or array
        Training loss values for Random Forest model
    ann_train_loss : list or array
        Training loss values for ANN model
    cnn_train_loss : list or array
        Training loss values for CNN model
    decision_tree_val_loss : list or array
        Validation loss values for Decision Tree model
    random_forest_val_loss : list or array
        Validation loss values for Random Forest model
    ann_val_loss : list or array
        Validation loss values for ANN model
    cnn_val_loss : list or array
        Validation loss values for CNN model
    save_dir : str
        Directory to save the plots (default: current directory)
    """
    
    # Define colors for each model
    colors = {
        'Decision Tree': '#1f77b4',      # blue
        'Random Forest': '#ff7f0e',      # orange
        'ANN': '#2ca02c',                # green
        'CNN': '#d62728'                 # red
    }
    
    # =====================================================================
    # GRAPH 1: Training Loss vs Epochs
    # =====================================================================
    plt.figure(figsize=(12, 7))
    
    plt.plot(epochs, decision_tree_train_loss, 
             color=colors['Decision Tree'], 
             linewidth=2.5, 
             marker='o', 
             markersize=4,
             label='Decision Tree',
             alpha=0.8)
    
    plt.plot(epochs, random_forest_train_loss, 
             color=colors['Random Forest'], 
             linewidth=2.5, 
             marker='s', 
             markersize=4,
             label='Random Forest',
             alpha=0.8)
    
    plt.plot(epochs, ann_train_loss, 
             color=colors['ANN'], 
             linewidth=2.5, 
             marker='^', 
             markersize=4,
             label='ANN',
             alpha=0.8)
    
    plt.plot(epochs, cnn_train_loss, 
             color=colors['CNN'], 
             linewidth=2.5, 
             marker='d', 
             markersize=4,
             label='CNN',
             alpha=0.8)
    
    # Formatting
    plt.xlabel('Epochs', fontsize=13, fontweight='bold')
    plt.ylabel('Training Loss', fontsize=13, fontweight='bold')
    plt.title('Training Loss Comparison Across Models', 
              fontsize=15, fontweight='bold', pad=20)
    plt.legend(loc='upper right', fontsize=11, frameon=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    plt.tight_layout()
    
    # Save graph
    plt.savefig(f'{save_dir}/training_loss_comparison.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: training_loss_comparison.png")
    plt.close()
    
    # =====================================================================
    # GRAPH 2: Validation Loss vs Epochs
    # =====================================================================
    plt.figure(figsize=(12, 7))
    
    plt.plot(epochs, decision_tree_val_loss, 
             color=colors['Decision Tree'], 
             linewidth=2.5, 
             marker='o', 
             markersize=4,
             label='Decision Tree',
             alpha=0.8)
    
    plt.plot(epochs, random_forest_val_loss, 
             color=colors['Random Forest'], 
             linewidth=2.5, 
             marker='s', 
             markersize=4,
             label='Random Forest',
             alpha=0.8)
    
    plt.plot(epochs, ann_val_loss, 
             color=colors['ANN'], 
             linewidth=2.5, 
             marker='^', 
             markersize=4,
             label='ANN',
             alpha=0.8)
    
    plt.plot(epochs, cnn_val_loss, 
             color=colors['CNN'], 
             linewidth=2.5, 
             marker='d', 
             markersize=4,
             label='CNN',
             alpha=0.8)
    
    # Formatting
    plt.xlabel('Epochs', fontsize=13, fontweight='bold')
    plt.ylabel('Validation Loss', fontsize=13, fontweight='bold')
    plt.title('Validation Loss Comparison Across Models', 
              fontsize=15, fontweight='bold', pad=20)
    plt.legend(loc='upper right', fontsize=11, frameon=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    plt.tight_layout()
    
    # Save graph
    plt.savefig(f'{save_dir}/validation_loss_comparison.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: validation_loss_comparison.png")
    plt.close()
    
    print("\n✓ All graphs generated successfully!")


def plot_accuracy_curves(
    epochs,
    decision_tree_train_acc,
    random_forest_train_acc,
    ann_train_acc,
    cnn_train_acc,
    decision_tree_val_acc,
    random_forest_val_acc,
    ann_val_acc,
    cnn_val_acc,
    save_dir="."
):
    """
    Plot training and validation accuracy curves for all models.
    
    Parameters:
    -----------
    epochs : list or array
        Epoch numbers (e.g., range(1, num_epochs + 1))
    decision_tree_train_acc : list or array
        Training accuracy values for Decision Tree model
    random_forest_train_acc : list or array
        Training accuracy values for Random Forest model
    ann_train_acc : list or array
        Training accuracy values for ANN model
    cnn_train_acc : list or array
        Training accuracy values for CNN model
    decision_tree_val_acc : list or array
        Validation accuracy values for Decision Tree model
    random_forest_val_acc : list or array
        Validation accuracy values for Random Forest model
    ann_val_acc : list or array
        Validation accuracy values for ANN model
    cnn_val_acc : list or array
        Validation accuracy values for CNN model
    save_dir : str
        Directory to save the plots (default: current directory)
    """
    
    # Define colors for each model
    colors = {
        'Decision Tree': '#1f77b4',      # blue
        'Random Forest': '#ff7f0e',      # orange
        'ANN': '#2ca02c',                # green
        'CNN': '#d62728'                 # red
    }
    
    # =====================================================================
    # GRAPH 1: Training Accuracy vs Epochs
    # =====================================================================
    plt.figure(figsize=(12, 7))
    
    plt.plot(epochs, decision_tree_train_acc, 
             color=colors['Decision Tree'], 
             linewidth=2.5, 
             marker='o', 
             markersize=4,
             label='Decision Tree',
             alpha=0.8)
    
    plt.plot(epochs, random_forest_train_acc, 
             color=colors['Random Forest'], 
             linewidth=2.5, 
             marker='s', 
             markersize=4,
             label='Random Forest',
             alpha=0.8)
    
    plt.plot(epochs, ann_train_acc, 
             color=colors['ANN'], 
             linewidth=2.5, 
             marker='^', 
             markersize=4,
             label='ANN',
             alpha=0.8)
    
    plt.plot(epochs, cnn_train_acc, 
             color=colors['CNN'], 
             linewidth=2.5, 
             marker='d', 
             markersize=4,
             label='CNN',
             alpha=0.8)
    
    # Formatting
    plt.xlabel('Epochs', fontsize=13, fontweight='bold')
    plt.ylabel('Training Accuracy', fontsize=13, fontweight='bold')
    plt.title('Training Accuracy Comparison Across Models', 
              fontsize=15, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    plt.tight_layout()
    
    # Save graph
    plt.savefig(f'{save_dir}/training_accuracy_comparison.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: training_accuracy_comparison.png")
    plt.close()
    
    # =====================================================================
    # GRAPH 2: Validation Accuracy vs Epochs
    # =====================================================================
    plt.figure(figsize=(12, 7))
    
    plt.plot(epochs, decision_tree_val_acc, 
             color=colors['Decision Tree'], 
             linewidth=2.5, 
             marker='o', 
             markersize=4,
             label='Decision Tree',
             alpha=0.8)
    
    plt.plot(epochs, random_forest_val_acc, 
             color=colors['Random Forest'], 
             linewidth=2.5, 
             marker='s', 
             markersize=4,
             label='Random Forest',
             alpha=0.8)
    
    plt.plot(epochs, ann_val_acc, 
             color=colors['ANN'], 
             linewidth=2.5, 
             marker='^', 
             markersize=4,
             label='ANN',
             alpha=0.8)
    
    plt.plot(epochs, cnn_val_acc, 
             color=colors['CNN'], 
             linewidth=2.5, 
             marker='d', 
             markersize=4,
             label='CNN',
             alpha=0.8)
    
    # Formatting
    plt.xlabel('Epochs', fontsize=13, fontweight='bold')
    plt.ylabel('Validation Accuracy', fontsize=13, fontweight='bold')
    plt.title('Validation Accuracy Comparison Across Models', 
              fontsize=15, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    plt.tight_layout()
    
    # Save graph
    plt.savefig(f'{save_dir}/validation_accuracy_comparison.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: validation_accuracy_comparison.png")
    plt.close()
    
    print("\n✓ All accuracy graphs generated successfully!")

    

def plot_separate_convergence_curves(
    epochs,
    decision_tree_train_loss,
    random_forest_train_loss,
    ann_train_loss,
    cnn_train_loss,
    decision_tree_val_loss,
    random_forest_val_loss,
    ann_val_loss,
    cnn_val_loss,
    save_dir="."
):
    """
    Alternative: Plot individual model convergence (Training vs Validation loss).
    This shows overfitting behavior per model.
    
    Parameters:
    -----------
    Same as plot_learning_curves()
    save_dir : str
        Directory to save the plots
    """
    
    models = {
        'Decision Tree': {
            'train': decision_tree_train_loss,
            'val': decision_tree_val_loss,
            'color': '#1f77b4'
        },
        'Random Forest': {
            'train': random_forest_train_loss,
            'val': random_forest_val_loss,
            'color': '#ff7f0e'
        },
        'ANN': {
            'train': ann_train_loss,
            'val': ann_val_loss,
            'color': '#2ca02c'
        },
        'CNN': {
            'train': cnn_train_loss,
            'val': cnn_val_loss,
            'color': '#d62728'
        }
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Convergence Analysis (Training vs Validation Loss)', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    for idx, (model_name, data) in enumerate(models.items()):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        ax.plot(epochs, data['train'], 
               color=data['color'], 
               linewidth=2.5, 
               marker='o', 
               markersize=4,
               label='Training Loss',
               alpha=0.8)
        
        ax.plot(epochs, data['val'], 
               color=data['color'], 
               linewidth=2.5, 
               marker='x', 
               markersize=5,
               linestyle='--',
               label='Validation Loss',
               alpha=0.8)
        
        ax.set_xlabel('Epochs', fontsize=11, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
        ax.set_title(model_name, fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/convergence_analysis.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: convergence_analysis.png")
    plt.close()


def plot_separate_accuracy_convergence_curves(
    epochs,
    decision_tree_train_acc,
    random_forest_train_acc,
    ann_train_acc,
    cnn_train_acc,
    decision_tree_val_acc,
    random_forest_val_acc,
    ann_val_acc,
    cnn_val_acc,
    save_dir="."
):
    """
    Plot individual model accuracy convergence (Training vs Validation accuracy).
    This shows model performance improvement and overfitting behavior per model.
    
    Parameters:
    -----------
    Same as plot_accuracy_curves()
    save_dir : str
        Directory to save the plots
    """
    
    models = {
        'Decision Tree': {
            'train': decision_tree_train_acc,
            'val': decision_tree_val_acc,
            'color': '#1f77b4'
        },
        'Random Forest': {
            'train': random_forest_train_acc,
            'val': random_forest_val_acc,
            'color': '#ff7f0e'
        },
        'ANN': {
            'train': ann_train_acc,
            'val': ann_val_acc,
            'color': '#2ca02c'
        },
        'CNN': {
            'train': cnn_train_acc,
            'val': cnn_val_acc,
            'color': '#d62728'
        }
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Accuracy Analysis (Training vs Validation Accuracy)', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    for idx, (model_name, data) in enumerate(models.items()):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        ax.plot(epochs, data['train'], 
               color=data['color'], 
               linewidth=2.5, 
               marker='o', 
               markersize=4,
               label='Training Accuracy',
               alpha=0.8)
        
        ax.plot(epochs, data['val'], 
               color=data['color'], 
               linewidth=2.5, 
               marker='x', 
               markersize=5,
               linestyle='--',
               label='Validation Accuracy',
               alpha=0.8)
        
        ax.set_xlabel('Epochs', fontsize=11, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title(model_name, fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
        ax.set_ylim([0, 1])  # Accuracy is between 0 and 1
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/accuracy_convergence_analysis.png', 
                dpi=300, bbox_inches='tight', format='png')
    print("✓ Saved: accuracy_convergence_analysis.png")
    plt.close()


# =========================================================================
# EXAMPLE USAGE
# =========================================================================
if __name__ == "__main__":
    """
    Example: Replace these with your actual loss values
    """
    
    # Example: Simulated loss data (replace with your actual values)
    num_epochs = 100
    epochs = np.arange(1, num_epochs + 1)
    
    # Simulated training loss values
    decision_tree_train_loss = 0.3 + 0.2 * np.exp(-epochs / 20) + np.random.normal(0, 0.01, num_epochs)
    random_forest_train_loss = 0.25 + 0.18 * np.exp(-epochs / 25) + np.random.normal(0, 0.008, num_epochs)
    ann_train_loss = 0.4 + 0.35 * np.exp(-epochs / 15) + np.random.normal(0, 0.012, num_epochs)
    cnn_train_loss = 0.35 + 0.3 * np.exp(-epochs / 20) + np.random.normal(0, 0.01, num_epochs)
    
    # Simulated validation loss values
    decision_tree_val_loss = 0.32 + 0.22 * np.exp(-epochs / 20) + np.random.normal(0, 0.015, num_epochs)
    random_forest_val_loss = 0.27 + 0.2 * np.exp(-epochs / 25) + np.random.normal(0, 0.012, num_epochs)
    ann_val_loss = 0.42 + 0.38 * np.exp(-epochs / 15) + np.random.normal(0, 0.018, num_epochs)
    cnn_val_loss = 0.38 + 0.33 * np.exp(-epochs / 20) + np.random.normal(0, 0.015, num_epochs)
    
    # Simulated training accuracy values (inverse relationship with loss)
    decision_tree_train_acc = 0.7 + 0.2 * (1 - np.exp(-epochs / 20)) - np.random.normal(0, 0.01, num_epochs)
    random_forest_train_acc = 0.75 + 0.18 * (1 - np.exp(-epochs / 25)) - np.random.normal(0, 0.008, num_epochs)
    ann_train_acc = 0.6 + 0.35 * (1 - np.exp(-epochs / 15)) - np.random.normal(0, 0.012, num_epochs)
    cnn_train_acc = 0.65 + 0.3 * (1 - np.exp(-epochs / 20)) - np.random.normal(0, 0.01, num_epochs)
    
    # Simulated validation accuracy values
    decision_tree_val_acc = 0.68 + 0.22 * (1 - np.exp(-epochs / 20)) - np.random.normal(0, 0.015, num_epochs)
    random_forest_val_acc = 0.73 + 0.2 * (1 - np.exp(-epochs / 25)) - np.random.normal(0, 0.012, num_epochs)
    ann_val_acc = 0.58 + 0.38 * (1 - np.exp(-epochs / 15)) - np.random.normal(0, 0.018, num_epochs)
    cnn_val_acc = 0.62 + 0.33 * (1 - np.exp(-epochs / 20)) - np.random.normal(0, 0.015, num_epochs)
    
    # Clip accuracy values to valid range [0, 1]
    decision_tree_train_acc = np.clip(decision_tree_train_acc, 0, 1)
    random_forest_train_acc = np.clip(random_forest_train_acc, 0, 1)
    ann_train_acc = np.clip(ann_train_acc, 0, 1)
    cnn_train_acc = np.clip(cnn_train_acc, 0, 1)
    decision_tree_val_acc = np.clip(decision_tree_val_acc, 0, 1)
    random_forest_val_acc = np.clip(random_forest_val_acc, 0, 1)
    ann_val_acc = np.clip(ann_val_acc, 0, 1)
    cnn_val_acc = np.clip(cnn_val_acc, 0, 1)
    
    # Generate graphs
    plot_learning_curves(
        epochs,
        decision_tree_train_loss,
        random_forest_train_loss,
        ann_train_loss,
        cnn_train_loss,
        decision_tree_val_loss,
        random_forest_val_loss,
        ann_val_loss,
        cnn_val_loss,
        save_dir="."
    )
    
    # Generate accuracy graphs
    plot_accuracy_curves(
        epochs,
        decision_tree_train_acc,
        random_forest_train_acc,
        ann_train_acc,
        cnn_train_acc,
        decision_tree_val_acc,
        random_forest_val_acc,
        ann_val_acc,
        cnn_val_acc,
        save_dir="."
    )
    
    # Optional: Generate loss convergence analysis
    plot_separate_convergence_curves(
        epochs,
        decision_tree_train_loss,
        random_forest_train_loss,
        ann_train_loss,
        cnn_train_loss,
        decision_tree_val_loss,
        random_forest_val_loss,
        ann_val_loss,
        cnn_val_loss,
        save_dir="."
    )
    
    # Optional: Generate accuracy convergence analysis
    plot_separate_accuracy_convergence_curves(
        epochs,
        decision_tree_train_acc,
        random_forest_train_acc,
        ann_train_acc,
        cnn_train_acc,
        decision_tree_val_acc,
        random_forest_val_acc,
        ann_val_acc,
        cnn_val_acc,
        save_dir="."
    )
