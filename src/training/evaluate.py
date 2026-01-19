"""
Evaluation scripts for hardware trojan detection models.
Computes metrics and generates evaluation reports.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Tuple
from pathlib import Path

from ..models.autoencoder import Autoencoder
from ..models.classifier import MLPClassifier, create_classifier
from ..dataset.loader import create_dataloader
from ..utils.metrics import compute_metrics, compute_confusion_matrix, format_metrics_report


def evaluate_autoencoder(model: Autoencoder,
                        test_loader: DataLoader,
                        threshold: float = 0.1,
                        device: str = 'cpu') -> Dict:
    """
    Evaluate autoencoder for anomaly detection.
    
    Args:
        model: Trained autoencoder model
        test_loader: Test data loader
        threshold: Reconstruction error threshold for anomaly detection
        device: Device to evaluate on
    
    Returns:
        Dictionary with evaluation results
    """
    model = model.to(device)
    model.eval()
    
    all_errors = []
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            
            # Compute reconstruction error
            reconstruction_error = model.compute_reconstruction_error(features)
            
            # Detect anomalies (trojans)
            is_anomaly, errors = model.detect_anomaly(features, threshold)
            
            all_errors.extend(errors.cpu().numpy())
            all_predictions.extend(is_anomaly.cpu().numpy().astype(int))
            all_labels.extend(labels.numpy())
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    errors = np.array(all_errors)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, errors)
    
    # Add reconstruction error statistics
    metrics['mean_reconstruction_error'] = float(np.mean(errors))
    metrics['std_reconstruction_error'] = float(np.std(errors))
    metrics['threshold'] = threshold
    
    # Confusion matrix
    cm = compute_confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def evaluate_classifier(model: torch.nn.Module,
                       test_loader: DataLoader,
                       device: str = 'cpu') -> Dict:
    """
    Evaluate classifier model.
    
    Args:
        model: Trained classifier model
        test_loader: Test data loader
        device: Device to evaluate on
    
    Returns:
        Dictionary with evaluation results
    """
    model = model.to(device)
    model.eval()
    
    all_predictions = []
    all_probas = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            
            # Get predictions
            outputs = model(features)
            probas = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_probas.extend(probas[:, 1].cpu().numpy())  # Probability of trojan class
            all_labels.extend(labels.numpy())
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_proba = np.array(all_probas)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_proba)
    
    # Confusion matrix
    cm = compute_confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics, y_proba


def evaluate_models(autoencoder: Autoencoder = None,
                   classifier: torch.nn.Module = None,
                   test_features: np.ndarray = None,
                   test_labels: np.ndarray = None,
                   batch_size: int = 32,
                   device: str = 'cpu',
                   autoencoder_threshold: float = 0.1) -> Dict:
    """
    Evaluate both models on test set.
    
    Args:
        autoencoder: Trained autoencoder model (optional)
        classifier: Trained classifier model (optional)
        test_features: Test features
        test_labels: Test labels
        batch_size: Batch size for evaluation
        device: Device to evaluate on
        autoencoder_threshold: Threshold for autoencoder anomaly detection
    
    Returns:
        Dictionary with evaluation results for both models
    """
    results = {}
    
    # Create test loader
    test_loader = create_dataloader(
        test_features, test_labels,
        batch_size=batch_size,
        shuffle=False
    )
    
    # Evaluate autoencoder
    if autoencoder is not None:
        print("Evaluating autoencoder...")
        autoencoder_results = evaluate_autoencoder(
            autoencoder, test_loader, autoencoder_threshold, device
        )
        results['autoencoder'] = autoencoder_results
        print(format_metrics_report(autoencoder_results))
    
    # Evaluate classifier
    if classifier is not None:
        print("Evaluating classifier...")
        classifier_results, y_proba = evaluate_classifier(
            classifier, test_loader, device
        )
        results['classifier'] = classifier_results
        results['classifier']['y_proba'] = y_proba
        print(format_metrics_report(classifier_results))
    
    return results


def save_evaluation_results(results: Dict, output_path: str):
    """
    Save evaluation results to file.
    
    Args:
        results: Evaluation results dictionary
        output_path: Path to save results
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as text report
    with open(output_path, 'w') as f:
        f.write("HARDWARE TROJAN DETECTION - EVALUATION RESULTS\n")
        f.write("=" * 60 + "\n\n")
        
        if 'autoencoder' in results:
            f.write("AUTOENCODER RESULTS:\n")
            f.write("-" * 60 + "\n")
            f.write(format_metrics_report(results['autoencoder']))
            f.write("\n\n")
        
        if 'classifier' in results:
            f.write("CLASSIFIER RESULTS:\n")
            f.write("-" * 60 + "\n")
            f.write(format_metrics_report(results['classifier']))
            f.write("\n\n")
    
    print(f"Saved evaluation results to {output_path}")

