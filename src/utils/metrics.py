"""
Security-relevant metrics for hardware trojan detection.
Focuses on false positive rate (FPR) as critical security metric.
"""

import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                   y_proba: np.ndarray = None) -> Dict[str, float]:
    """
    Compute comprehensive security metrics.
    
    Args:
        y_true: True labels (0 = clean, 1 = trojan)
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for ROC-AUC)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Basic classification metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Security-critical metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    metrics['true_negative_rate'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    # Additional metrics
    metrics['true_positives'] = int(tp)
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    
    # ROC-AUC if probabilities available
    if y_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['roc_auc'] = 0.0
    
    return metrics


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        2x2 confusion matrix
    """
    return confusion_matrix(y_true, y_pred)


def format_metrics_report(metrics: Dict[str, float]) -> str:
    """
    Format metrics as a readable report.
    
    Args:
        metrics: Dictionary of metrics
        
    Returns:
        Formatted string report
    """
    report = "=" * 60 + "\n"
    report += "HARDWARE TROJAN DETECTION METRICS\n"
    report += "=" * 60 + "\n\n"
    
    report += "Classification Performance:\n"
    report += f"  Accuracy:        {metrics['accuracy']:.4f}\n"
    report += f"  Precision:       {metrics['precision']:.4f}\n"
    report += f"  Recall:          {metrics['recall']:.4f}\n"
    report += f"  F1 Score:        {metrics['f1_score']:.4f}\n"
    
    if 'roc_auc' in metrics:
        report += f"  ROC-AUC:         {metrics['roc_auc']:.4f}\n"
    
    report += "\nSecurity-Critical Metrics:\n"
    report += f"  True Positive Rate (TPR):  {metrics['true_positive_rate']:.4f}\n"
    report += f"  False Positive Rate (FPR): {metrics['false_positive_rate']:.4f} ⚠️\n"
    report += f"  True Negative Rate (TNR):  {metrics['true_negative_rate']:.4f}\n"
    report += f"  False Negative Rate (FNR): {metrics['false_negative_rate']:.4f}\n"
    
    report += "\nConfusion Matrix Breakdown:\n"
    report += f"  True Positives:  {metrics['true_positives']}\n"
    report += f"  True Negatives:  {metrics['true_negatives']}\n"
    report += f"  False Positives: {metrics['false_positives']}\n"
    report += f"  False Negatives: {metrics['false_negatives']}\n"
    
    report += "\n" + "=" * 60 + "\n"
    report += "⚠️  False Positive Rate (FPR) is critical for production security.\n"
    report += "   Low FPR minimizes false alarms in operational systems.\n"
    report += "=" * 60 + "\n"
    
    return report

