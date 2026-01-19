#!/usr/bin/env python3
"""
Main entry point for hardware trojan detection system.
Orchestrates the complete pipeline: simulation → trojan injection → 
feature extraction → dataset → training → evaluation → visualization.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config import Config
from src.dataset.generator import DatasetGenerator
from src.dataset.loader import load_splits, create_dataloader
from src.models.autoencoder import create_autoencoder
from src.models.classifier import create_classifier
from src.training.train import train_autoencoder, train_classifier
from src.training.evaluate import evaluate_models, save_evaluation_results
from src.utils.visualization import (
    plot_power_traces, plot_confusion_matrix, plot_detection_confidence,
    plot_training_history
)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_data(config: Config):
    """Generate dataset from simulations."""
    print("=" * 60)
    print("STEP 1: DATASET GENERATION")
    print("=" * 60)
    
    generator = DatasetGenerator(config.config)
    splits = generator.generate_and_save()
    
    return splits


def train_models(config: Config, splits: dict):
    """Train autoencoder and classifier models."""
    print("\n" + "=" * 60)
    print("STEP 2: MODEL TRAINING")
    print("=" * 60)
    
    device = config.get('training.device', 'cpu')
    model_dir = config.get('training.model_dir', 'outputs/models')
    
    # Load training and validation data
    train_features, train_labels = splits['train']
    val_features, val_labels = splits['val']
    
    # Create data loaders
    train_loader = create_dataloader(
        train_features, train_labels,
        batch_size=config.get('models.classifier.batch_size', 32),
        shuffle=True
    )
    
    val_loader = create_dataloader(
        val_features, val_labels,
        batch_size=config.get('models.classifier.batch_size', 32),
        shuffle=False
    )
    
    # Train autoencoder (only on clean data)
    print("\nTraining Autoencoder...")
    clean_train_features = train_features[train_labels == 0]
    clean_train_loader = create_dataloader(
        clean_train_features, np.zeros(len(clean_train_features)),
        batch_size=config.get('models.autoencoder.batch_size', 32),
        shuffle=True
    )
    
    clean_val_features = val_features[val_labels == 0]
    clean_val_loader = create_dataloader(
        clean_val_features, np.zeros(len(clean_val_features)),
        batch_size=config.get('models.autoencoder.batch_size', 32),
        shuffle=False
    )
    
    autoencoder = create_autoencoder(
        input_dim=config.get('models.autoencoder.input_dim', 50),
        config=config['models']['autoencoder']
    )
    
    autoencoder_history = train_autoencoder(
        autoencoder, clean_train_loader, clean_val_loader,
        config['models']['autoencoder'], device, model_dir
    )
    
    # Train classifier
    print("\nTraining Classifier...")
    classifier = create_classifier(
        input_dim=config.get('models.classifier.input_dim', 50),
        model_type='mlp',
        config=config['models']['classifier']
    )
    
    classifier_history = train_classifier(
        classifier, train_loader, val_loader,
        config['models']['classifier'], device, model_dir
    )
    
    return autoencoder, classifier, autoencoder_history, classifier_history


def evaluate_models_pipeline(config: Config, splits: dict,
                            autoencoder, classifier):
    """Evaluate trained models."""
    print("\n" + "=" * 60)
    print("STEP 3: MODEL EVALUATION")
    print("=" * 60)
    
    device = config.get('training.device', 'cpu')
    test_features, test_labels = splits['test']
    
    # Evaluate models
    results = evaluate_models(
        autoencoder=autoencoder,
        classifier=classifier,
        test_features=test_features,
        test_labels=test_labels,
        batch_size=config.get('models.classifier.batch_size', 32),
        device=device,
        autoencoder_threshold=config.get('models.autoencoder.reconstruction_threshold', 0.1)
    )
    
    # Save evaluation results
    output_path = Path(config.get('paths.outputs', 'outputs')) / 'evaluation_results.txt'
    save_evaluation_results(results, str(output_path))
    
    return results


def generate_visualizations(config: Config, splits: dict,
                           autoencoder, classifier, results: dict,
                           autoencoder_history: dict, classifier_history: dict):
    """Generate visualization plots."""
    print("\n" + "=" * 60)
    print("STEP 4: VISUALIZATION")
    print("=" * 60)
    
    plot_dir = Path(config.get('paths.plots', 'outputs/plots'))
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot training history
    if 'train_loss' in autoencoder_history:
        plot_training_history(
            autoencoder_history['train_loss'],
            autoencoder_history['val_loss'],
            save_path=str(plot_dir / 'autoencoder_training_history.png'),
            title="Autoencoder Training History"
        )
    
    if 'train_loss' in classifier_history:
        plot_training_history(
            classifier_history['train_loss'],
            classifier_history['val_loss'],
            train_accs=classifier_history.get('train_acc'),
            val_accs=classifier_history.get('val_acc'),
            save_path=str(plot_dir / 'classifier_training_history.png'),
            title="Classifier Training History"
        )
    
    # Plot confusion matrices
    if 'autoencoder' in results:
        cm = np.array(results['autoencoder']['confusion_matrix'])
        y_true = np.array([0, 0, 1, 1])  # Placeholder - would need actual test labels
        y_pred = np.array([0, 1, 0, 1])  # Placeholder
        # For proper confusion matrix, we'd need to re-run evaluation
        # This is a simplified version
    
    if 'classifier' in results:
        cm = np.array(results['classifier']['confusion_matrix'])
        # Get test labels for proper plotting
        test_features, test_labels = splits['test']
        test_loader = create_dataloader(test_features, test_labels, batch_size=32, shuffle=False)
        
        all_preds = []
        all_labels = []
        device = config.get('training.device', 'cpu')
        classifier = classifier.to(device)
        classifier.eval()
        
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(device)
                outputs = classifier(features)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        plot_confusion_matrix(
            np.array(all_labels),
            np.array(all_preds),
            save_path=str(plot_dir / 'classifier_confusion_matrix.png'),
            title="Classifier Confusion Matrix"
        )
        
        # Plot detection confidence
        if 'y_proba' in results['classifier']:
            plot_detection_confidence(
                np.array(all_labels),
                results['classifier']['y_proba'],
                save_path=str(plot_dir / 'detection_confidence.png'),
                title="Detection Confidence Scores"
            )
    
    # Generate example power trace comparison
    print("Generating example power trace comparison...")
    # Create a quick example simulation
    from src.simulation.hardware_graph import HardwareGraph
    from src.simulation.antigravity_env import AntigravityEnv
    from src.trojans.combinational import CombinationalTrojan
    
    # Clean simulation
    clean_graph = HardwareGraph(num_components=config.get('simulation.num_components', 15))
    clean_env = AntigravityEnv(clean_graph, time_steps=100, sampling_rate=1)
    clean_results = clean_env.run_simulation()
    clean_power = np.sum(clean_results['power_trace'], axis=1)
    
    # Trojan simulation
    trojan_graph = HardwareGraph(num_components=config.get('simulation.num_components', 15))
    trojan = CombinationalTrojan()
    trojan.inject(trojan_graph, target_component=0)
    trojan_env = AntigravityEnv(trojan_graph, time_steps=100, sampling_rate=1)
    
    # Run with trojan activation
    trojan_env.power_traces = []
    for t in range(100):
        trojan.activate(trojan_graph, t)
        trojan_graph.propagate_signals(t)
        if t % 1 == 0:
            power = trojan_graph.get_power_trace()
            trojan_env.power_traces.append(power)
    
    trojan_power = np.sum(np.array(trojan_env.power_traces), axis=1)
    
    plot_power_traces(
        clean_power, trojan_power,
        save_path=str(plot_dir / 'power_trace_comparison.png'),
        title="Power Traces: Clean vs Trojan-Infected Hardware"
    )
    
    print(f"Visualizations saved to {plot_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Hardware Trojan Detection System'
    )
    parser.add_argument(
        '--config', type=str, default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--generate-data-only', action='store_true',
        help='Only generate dataset, skip training and evaluation'
    )
    parser.add_argument(
        '--train-only', action='store_true',
        help='Only train models (assumes dataset exists)'
    )
    parser.add_argument(
        '--eval-only', action='store_true',
        help='Only evaluate models (assumes models are trained)'
    )
    parser.add_argument(
        '--skip-viz', action='store_true',
        help='Skip visualization generation'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = Config(args.config)
    
    # Set random seed for reproducibility
    seed = config.get('dataset.seed', 42)
    set_seed(seed)
    
    # Determine what to run
    run_full_pipeline = not (args.generate_data_only or args.train_only or args.eval_only)
    
    splits = None
    autoencoder = None
    classifier = None
    results = None
    autoencoder_history = None
    classifier_history = None
    
    # Generate data
    if run_full_pipeline or args.generate_data_only:
        splits = generate_data(config)
        if args.generate_data_only:
            print("\nDataset generation complete. Exiting.")
            return
    
    # Load splits if not generated
    if splits is None:
        data_dir = config.get('dataset.data_dir', 'outputs/datasets')
        splits = load_splits(data_dir)
    
    # Train models
    if run_full_pipeline or args.train_only:
        autoencoder, classifier, autoencoder_history, classifier_history = train_models(config, splits)
        if args.train_only:
            print("\nModel training complete. Exiting.")
            return
    
    # Load models if not trained
    if autoencoder is None or classifier is None:
        device = config.get('training.device', 'cpu')
        model_dir = Path(config.get('training.model_dir', 'outputs/models'))
        
        # Load autoencoder
        autoencoder = create_autoencoder(
            input_dim=config.get('models.autoencoder.input_dim', 50),
            config=config['models']['autoencoder']
        )
        autoencoder.load_state_dict(
            torch.load(model_dir / 'autoencoder_best.pth', map_location=device)['model_state_dict']
        )
        
        # Load classifier
        classifier = create_classifier(
            input_dim=config.get('models.classifier.input_dim', 50),
            model_type='mlp',
            config=config['models']['classifier']
        )
        classifier.load_state_dict(
            torch.load(model_dir / 'classifier_best.pth', map_location=device)['model_state_dict']
        )
    
    # Evaluate models
    if run_full_pipeline or args.eval_only:
        results = evaluate_models_pipeline(config, splits, autoencoder, classifier)
        if args.eval_only:
            print("\nModel evaluation complete. Exiting.")
            return
    
    # Generate visualizations
    if not args.skip_viz and results is not None:
        generate_visualizations(
            config, splits, autoencoder, classifier, results,
            autoencoder_history or {}, classifier_history or {}
        )
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"Results saved to: {config.get('paths.outputs', 'outputs')}")


if __name__ == '__main__':
    main()

