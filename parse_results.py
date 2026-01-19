#!/usr/bin/env python3
"""
Parse evaluation results and generate JSON for web dashboard.
"""

import json
import re
from pathlib import Path

def parse_evaluation_results(filepath):
    """Parse evaluation results text file into structured data."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    results = {
        'autoencoder': {},
        'classifier': {}
    }
    
    # Parse autoencoder section
    ae_section = re.search(r'AUTOENCODER RESULTS:.*?CLASSIFIER RESULTS:', content, re.DOTALL)
    if ae_section:
        ae_text = ae_section.group(0)
        results['autoencoder'] = extract_metrics(ae_text)
    
    # Parse classifier section
    clf_section = re.search(r'CLASSIFIER RESULTS:.*', content, re.DOTALL)
    if clf_section:
        clf_text = clf_section.group(0)
        results['classifier'] = extract_metrics(clf_text)
    
    return results

def extract_metrics(text):
    """Extract metrics from text section."""
    metrics = {}
    
    # Extract numeric values
    patterns = {
        'accuracy': r'Accuracy:\s+([\d.]+)',
        'precision': r'Precision:\s+([\d.]+)',
        'recall': r'Recall:\s+([\d.]+)',
        'f1_score': r'F1 Score:\s+([\d.]+)',
        'roc_auc': r'ROC-AUC:\s+([\d.]+)',
        'true_positive_rate': r'True Positive Rate \(TPR\):\s+([\d.]+)',
        'false_positive_rate': r'False Positive Rate \(FPR\):\s+([\d.]+)',
        'true_negative_rate': r'True Negative Rate \(TNR\):\s+([\d.]+)',
        'false_negative_rate': r'False Negative Rate \(FNR\):\s+([\d.]+)',
        'true_positives': r'True Positives:\s+(\d+)',
        'true_negatives': r'True Negatives:\s+(\d+)',
        'false_positives': r'False Positives:\s+(\d+)',
        'false_negatives': r'False Negatives:\s+(\d+)',
    }
    
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            value = match.group(1)
            # Convert to float or int
            if '.' in value:
                metrics[key] = float(value)
            else:
                metrics[key] = int(value)
    
    return metrics

def main():
    """Generate JSON file from evaluation results."""
    results_file = Path('outputs/evaluation_results.txt')
    
    if not results_file.exists():
        print(f"Error: {results_file} not found!")
        return
    
    results = parse_evaluation_results(results_file)
    
    # Save as JSON
    json_file = Path('outputs/evaluation_results.json')
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Parsed evaluation results")
    print(f"✓ Saved to {json_file}")
    print(f"\nAutoencoder metrics: {len(results['autoencoder'])} found")
    print(f"Classifier metrics: {len(results['classifier'])} found")

if __name__ == '__main__':
    main()

