# AI-Enabled Detection and Simulation of Hardware Trojan Attacks in Industrial Systems

A complete, production-grade prototype system for simulating industrial hardware behavior, injecting hardware trojan scenarios, extracting side-channel features, training AI models, and detecting trojan-infected hardware with high accuracy.

## Overview

This system provides an end-to-end solution for hardware trojan detection using AI/ML techniques. It simulates industrial hardware systems, injects various types of hardware trojans, extracts side-channel features (power, timing, signals), and trains machine learning models to detect trojan-infected hardware.

### Security Context

Hardware trojans are malicious modifications to integrated circuits that can compromise system security, leak sensitive information, or cause system failures. This system addresses the critical need for detecting such threats in industrial systems where security and reliability are paramount.

## Features

- **Hardware Simulation**: Virtual industrial hardware environment using graph-based modeling (NetworkX)
- **Trojan Injection**: Multiple trojan types (Combinational, Sequential, Trigger-based, Always-on)
- **Side-Channel Analysis**: Power, timing, and signal feature extraction
- **AI Detection Models**: 
  - Autoencoder for anomaly detection
  - MLP/CNN classifier for binary classification
- **Comprehensive Evaluation**: Security-focused metrics including false positive rate
- **Visualization**: Power traces, confusion matrices, detection confidence plots

## Architecture

The system follows a modular pipeline:

```
Hardware Simulation → Trojan Injection → Feature Extraction → 
Dataset Generation → Model Training → Evaluation → Visualization
```

### System Components

1. **Simulation Layer** (`src/simulation/`)
   - `hardware_graph.py`: NetworkX-based hardware graph modeling
   - `antigravity_env.py`: Time-step based simulation engine
   - `signal_models.py`: Signal types and propagation models

2. **Trojan Engine** (`src/trojans/`)
   - `base_trojan.py`: Abstract base class
   - `combinational.py`: Combinational trojan
   - `sequential.py`: Sequential trojan
   - `trigger_based.py`: Trigger-based trojan
   - `always_on.py`: Always-on trojan

3. **Feature Extraction** (`src/features/`)
   - `side_channel.py`: Power, timing, signal feature extraction
   - `feature_extractor.py`: ML-ready feature vector generation

4. **Dataset Pipeline** (`src/dataset/`)
   - `generator.py`: Dataset generation from simulations
   - `loader.py`: PyTorch DataLoader integration

5. **ML Models** (`src/models/`)
   - `autoencoder.py`: Anomaly detection autoencoder
   - `classifier.py`: MLP and CNN classifiers

6. **Training** (`src/training/`)
   - `train.py`: Training loops with early stopping
   - `evaluate.py`: Evaluation and metrics computation

7. **Utilities** (`src/utils/`)
   - `config.py`: Configuration management
   - `metrics.py`: Security-relevant metrics
   - `visualization.py`: Plotting utilities

## Installation

### Requirements

- Python 3.10+
- NumPy, SciPy
- PyTorch
- scikit-learn
- matplotlib
- networkx
- PyYAML

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python main.py --help
```

## Usage

### Full Pipeline

Run the complete pipeline (simulation → training → evaluation → visualization):

```bash
python main.py
```

### Step-by-Step Execution

1. **Generate Dataset Only**:
```bash
python main.py --generate-data-only
```

2. **Train Models Only** (assumes dataset exists):
```bash
python main.py --train-only
```

3. **Evaluate Models Only** (assumes models are trained):
```bash
python main.py --eval-only
```

4. **Skip Visualization**:
```bash
python main.py --skip-viz
```

### Configuration

Edit `config.yaml` to customize:
- Hardware simulation parameters (number of components, time steps)
- Trojan injection settings (types, activation modes)
- Feature extraction parameters
- Model hyperparameters (learning rate, batch size, epochs)
- Dataset generation settings

## Output Structure

The system generates outputs in the `outputs/` directory:

```
outputs/
├── datasets/
│   ├── train_dataset.npz
│   ├── val_dataset.npz
│   ├── test_dataset.npz
│   └── full_dataset.npz
├── models/
│   ├── autoencoder_best.pth
│   └── classifier_best.pth
├── plots/
│   ├── power_trace_comparison.png
│   ├── classifier_confusion_matrix.png
│   ├── detection_confidence.png
│   ├── autoencoder_training_history.png
│   └── classifier_training_history.png
└── evaluation_results.txt
```

## Expected Outputs

### Metrics

The evaluation produces security-focused metrics:

- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate among predictions
- **Recall**: Detection rate of trojans
- **False Positive Rate (FPR)**: Critical for production security (low FPR minimizes false alarms)
- **False Negative Rate (FNR)**: Missed detections

### Visualizations

1. **Power Traces**: Comparison of clean vs trojan-infected hardware power consumption
2. **Confusion Matrix**: Classification performance breakdown
3. **Detection Confidence**: Distribution of confidence scores for clean and trojan samples
4. **Training History**: Loss and accuracy curves over epochs

## Security Relevance

### Threat Model

The system models realistic hardware trojan threats:

- **Combinational Trojans**: Activate based on current signal values
- **Sequential Trojans**: Activate after sequence of events
- **Trigger-based Trojans**: Activate on specific conditions (thresholds, patterns, timing)
- **Always-on Trojans**: Continuously modify behavior

### Detection Approach

1. **Anomaly Detection (Autoencoder)**: 
   - Trained only on clean hardware
   - Detects trojans as reconstruction errors above threshold
   - Unsupervised approach

2. **Supervised Classification**:
   - Trained on labeled data (clean + trojan)
   - Binary classification: clean vs trojan-infected
   - Higher accuracy but requires labeled data

### Side-Channel Analysis

The system extracts features from:
- **Power Consumption**: Per-component and total power traces
- **Timing Variations**: Signal propagation delays, clock skew
- **Signal Anomalies**: Unexpected values, glitches, transitions

These side-channel features are difficult for attackers to hide and provide strong indicators of trojan presence.

## Reproducibility

The system ensures reproducibility through:
- Random seed configuration (default: 42)
- Deterministic simulation execution
- Saved model checkpoints
- Dataset versioning

## Extending the System

### Adding New Trojan Types

1. Create a new class inheriting from `BaseTrojan` in `src/trojans/`
2. Implement `inject()`, `activate()`, and `modify_behavior()` methods
3. Add to trojan types list in `config.yaml`

### Adding New Features

1. Extend `SideChannelExtractor` in `src/features/side_channel.py`
2. Update feature counts in `config.yaml`
3. Retrain models with new features

### Custom Hardware Models

1. Modify `HardwareGraph` in `src/simulation/hardware_graph.py`
2. Add new component types to `PowerModel` in `src/simulation/signal_models.py`
3. Update configuration accordingly

## Limitations and Future Work

- Current simulation is simplified (no physical constraints)
- Limited to small-scale hardware (10-20 components by default)
- Feature extraction could be enhanced with domain-specific knowledge
- Real-world validation needed with actual hardware

Future improvements:
- Support for larger hardware systems
- More sophisticated trojan models
- Integration with real hardware measurements
- Ensemble methods for improved detection

## License

This is a research prototype for hardware security research and education.

## Citation

If you use this system in your research, please cite:

```
AI-Enabled Detection and Simulation of Hardware Trojan Attacks in Industrial Systems
[Your Institution/Name]
```

## Contact

For questions or issues, please refer to the project documentation or create an issue in the repository.

---

**Note**: This system is designed for research and educational purposes. For production security systems, additional validation and hardening are required.
