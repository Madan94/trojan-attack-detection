"""
Visualization utilities for hardware trojan detection.
Generates plots for power traces, detection results, and confusion matrices.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import confusion_matrix

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_power_traces(clean_trace: np.ndarray, infected_trace: np.ndarray,
                      time_steps: Optional[np.ndarray] = None,
                      save_path: Optional[str] = None,
                      title: str = "Power Traces: Clean vs Trojan-Infected"):
    """
    Plot power traces comparing clean and trojan-infected hardware.
    
    Args:
        clean_trace: Power trace from clean hardware (1D array)
        infected_trace: Power trace from trojan-infected hardware (1D array)
        time_steps: Time step values (optional, defaults to indices)
        save_path: Path to save plot (optional)
        title: Plot title
    """
    if time_steps is None:
        time_steps = np.arange(len(clean_trace))
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: Overlay comparison
    axes[0].plot(time_steps, clean_trace, label='Clean Hardware', 
                 color='blue', alpha=0.7, linewidth=1.5)
    axes[0].plot(time_steps, infected_trace, label='Trojan-Infected', 
                 color='red', alpha=0.7, linewidth=1.5)
    axes[0].set_xlabel('Time Step')
    axes[0].set_ylabel('Power Consumption (mW)')
    axes[0].set_title(f'{title} - Overlay')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Difference
    diff = infected_trace - clean_trace
    axes[1].plot(time_steps, diff, label='Power Difference', 
                color='orange', linewidth=1.5)
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1].fill_between(time_steps, diff, 0, alpha=0.3, color='orange')
    axes[1].set_xlabel('Time Step')
    axes[1].set_ylabel('Power Difference (mW)')
    axes[1].set_title('Power Anomaly (Infected - Clean)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved power trace plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                         save_path: Optional[str] = None,
                         title: str = "Confusion Matrix"):
    """
    Plot confusion matrix as heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save plot (optional)
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Clean', 'Trojan'],
                yticklabels=['Clean', 'Trojan'],
                cbar_kws={'label': 'Count'})
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_detection_confidence(y_true: np.ndarray, y_proba: np.ndarray,
                             save_path: Optional[str] = None,
                             title: str = "Detection Confidence Scores"):
    """
    Plot detection confidence scores for clean and trojan samples.
    
    Args:
        y_true: True labels (0 = clean, 1 = trojan)
        y_proba: Predicted probabilities
        save_path: Path to save plot (optional)
        title: Plot title
    """
    clean_proba = y_proba[y_true == 0]
    trojan_proba = y_proba[y_true == 1]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(clean_proba, bins=30, alpha=0.7, label='Clean Hardware', 
                color='blue', edgecolor='black')
    axes[0].hist(trojan_proba, bins=30, alpha=0.7, label='Trojan-Infected', 
                color='red', edgecolor='black')
    axes[0].set_xlabel('Detection Confidence (Probability)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'{title} - Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    data_to_plot = [clean_proba, trojan_proba]
    bp = axes[1].boxplot(data_to_plot, labels=['Clean', 'Trojan'],
                         patch_artist=True)
    bp['boxes'][0].set_facecolor('blue')
    bp['boxes'][1].set_facecolor('red')
    axes[1].set_ylabel('Detection Confidence (Probability)')
    axes[1].set_title(f'{title} - Box Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confidence plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(train_losses: List[float], val_losses: List[float],
                         train_accs: Optional[List[float]] = None,
                         val_accs: Optional[List[float]] = None,
                         save_path: Optional[str] = None,
                         title: str = "Training History"):
    """
    Plot training and validation loss/accuracy over epochs.
    
    Args:
        train_losses: Training losses per epoch
        val_losses: Validation losses per epoch
        train_accs: Training accuracies per epoch (optional)
        val_accs: Validation accuracies per epoch (optional)
        save_path: Path to save plot (optional)
        title: Plot title
    """
    num_plots = 2 if train_accs is not None else 1
    fig, axes = plt.subplots(1, num_plots, figsize=(14, 5))
    
    if num_plots == 1:
        axes = [axes]
    
    epochs = np.arange(1, len(train_losses) + 1)
    
    # Loss plot
    axes[0].plot(epochs, train_losses, label='Training Loss', 
                color='blue', linewidth=2)
    axes[0].plot(epochs, val_losses, label='Validation Loss', 
                color='red', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{title} - Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot (if available)
    if train_accs is not None:
        axes[1].plot(epochs, train_accs, label='Training Accuracy', 
                    color='blue', linewidth=2)
        axes[1].plot(epochs, val_accs, label='Validation Accuracy', 
                    color='red', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title(f'{title} - Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_feature_importance(feature_names: List[str], importances: np.ndarray,
                           top_k: int = 20,
                           save_path: Optional[str] = None,
                           title: str = "Top Feature Importances"):
    """
    Plot feature importances for trojan detection.
    
    Args:
        feature_names: Names of features
        importances: Importance scores
        top_k: Number of top features to display
        save_path: Path to save plot (optional)
        title: Plot title
    """
    # Get top k features
    top_indices = np.argsort(importances)[-top_k:][::-1]
    top_names = [feature_names[i] for i in top_indices]
    top_importances = importances[top_indices]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top_importances, align='center', color='steelblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names)
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved feature importance plot to {save_path}")
    else:
        plt.show()
    
    plt.close()

