"""
Dataset generator for hardware trojan detection.
Generates clean and trojan-infected simulations, extracts features, and creates labeled datasets.
"""

import numpy as np
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

from ..simulation.hardware_graph import HardwareGraph
from ..simulation.antigravity_env import AntigravityEnv
from ..trojans.base_trojan import BaseTrojan
from ..trojans.combinational import CombinationalTrojan
from ..trojans.sequential import SequentialTrojan
from ..trojans.trigger_based import TriggerBasedTrojan
from ..trojans.always_on import AlwaysOnTrojan
from ..features.feature_extractor import FeatureExtractor


class DatasetGenerator:
    """Generates labeled datasets for hardware trojan detection."""
    
    def __init__(self, config: dict):
        """
        Initialize dataset generator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.sim_config = config['simulation']
        self.trojan_config = config['trojans']
        self.dataset_config = config['dataset']
        self.feature_config = config['features']
        
        # Initialize feature extractor
        self.feature_extractor = FeatureExtractor(
            power_features=self.feature_config['power_features'],
            timing_features=self.feature_config['timing_features'],
            signal_features=self.feature_config['signal_features'],
            normalize=self.feature_config['normalize']
        )
        
        # Set random seed for reproducibility
        self._set_seed(self.dataset_config.get('seed', 42))
    
    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
    
    def _create_trojan(self, trojan_type: str) -> BaseTrojan:
        """
        Create a trojan instance of specified type.
        
        Args:
            trojan_type: Type of trojan ('combinational', 'sequential', 'trigger_based', 'always_on')
        
        Returns:
            Trojan instance
        """
        activation_mode = self.trojan_config.get('activation_mode', 'both')
        activation_prob = self.trojan_config.get('probabilistic_rate', 0.3)
        
        if trojan_type == 'combinational':
            return CombinationalTrojan(
                trigger_pattern=np.random.uniform(0.6, 0.9),
                power_modification=np.random.uniform(0.1, 0.3),
                activation_mode=activation_mode,
                activation_probability=activation_prob
            )
        elif trojan_type == 'sequential':
            return SequentialTrojan(
                sequence_length=np.random.randint(2, 5),
                power_modification=np.random.uniform(0.15, 0.35),
                activation_mode=activation_mode,
                activation_probability=activation_prob
            )
        elif trojan_type == 'trigger_based':
            return TriggerBasedTrojan(
                trigger_type=np.random.choice(['threshold', 'pattern', 'timing']),
                trigger_value=np.random.uniform(0.5, 0.8),
                power_modification=np.random.uniform(0.1, 0.3),
                timing_modification=np.random.uniform(0.1, 0.2),
                activation_mode=activation_mode,
                activation_probability=activation_prob,
                time_based=np.random.choice([True, False])
            )
        elif trojan_type == 'always_on':
            return AlwaysOnTrojan(
                power_drain=np.random.uniform(0.1, 0.2),
                signal_modification=np.random.uniform(0.05, 0.15),
                timing_modification=np.random.uniform(0.05, 0.1)
            )
        else:
            raise ValueError(f"Unknown trojan type: {trojan_type}")
    
    def _generate_clean_simulation(self) -> Dict[str, np.ndarray]:
        """
        Generate a clean hardware simulation (no trojan).
        
        Returns:
            Simulation results dictionary
        """
        # Create hardware graph
        hardware_graph = HardwareGraph(
            num_components=self.sim_config['num_components']
        )
        
        # Create simulation environment
        env = AntigravityEnv(
            hardware_graph=hardware_graph,
            time_steps=self.sim_config['time_steps'],
            sampling_rate=self.sim_config['sampling_rate']
        )
        
        # Run simulation
        results = env.run_simulation()
        
        return results
    
    def _generate_trojan_simulation(self, trojan_type: Optional[str] = None) -> Tuple[Dict[str, np.ndarray], BaseTrojan]:
        """
        Generate a trojan-infected hardware simulation.
        
        Args:
            trojan_type: Optional specific trojan type (None = random)
        
        Returns:
            Tuple of (simulation results, trojan instance)
        """
        # Create hardware graph
        hardware_graph = HardwareGraph(
            num_components=self.sim_config['num_components']
        )
        
        # Select and inject trojan
        if trojan_type is None:
            available_types = self.trojan_config.get('types', ['combinational'])
            trojan_type = np.random.choice(available_types)
        
        trojan = self._create_trojan(trojan_type)
        
        # Inject trojan
        target_component = np.random.choice(list(hardware_graph.graph.nodes()))
        trojan.inject(hardware_graph, target_component)
        
        # Create simulation environment
        env = AntigravityEnv(
            hardware_graph=hardware_graph,
            time_steps=self.sim_config['time_steps'],
            sampling_rate=self.sim_config['sampling_rate']
        )
        
        # Run simulation with trojan activation
        # Manually activate trojan during simulation steps
        time_steps = self.sim_config['time_steps']
        sampling_rate = self.sim_config['sampling_rate']
        
        # Reset storage
        env.power_traces = []
        env.timing_traces = []
        env.signal_traces = []
        env.component_states = []
        
        # Run simulation with trojan activation
        for t in range(time_steps):
            # Activate trojan (if conditions met)
            trojan.activate(hardware_graph, t)
            
            # Propagate signals (trojan modifies behavior if active)
            hardware_graph.propagate_signals(t)
            
            # Sample data
            if t % sampling_rate == 0:
                power = hardware_graph.get_power_trace()
                env.power_traces.append(power)
                
                timing = hardware_graph.get_timing_trace()
                env.timing_traces.append(timing)
                
                signals = hardware_graph.get_signal_trace()
                env.signal_traces.append(signals)
                
                states = np.array([
                    hardware_graph.get_component_state(node)
                    for node in sorted(hardware_graph.graph.nodes())
                ])
                env.component_states.append(states)
        
        # Convert to numpy arrays
        results = {
            'power_trace': np.array(env.power_traces),
            'timing_trace': np.array(env.timing_traces),
            'signal_trace': np.array(env.signal_traces),
            'component_states': np.array(env.component_states),
            'time_steps': np.arange(0, time_steps, sampling_rate)
        }
        
        return results, trojan
    
    def generate_dataset(self, num_samples: Optional[int] = None,
                        clean_ratio: Optional[float] = None,
                        trojan_ratio: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate complete dataset with features and labels.
        
        Args:
            num_samples: Total number of samples (None = use config)
            clean_ratio: Ratio of clean samples (None = use config)
            trojan_ratio: Ratio of trojan samples (None = use config)
        
        Returns:
            Tuple of (features, labels)
            - features: (num_samples, feature_dim) array
            - labels: (num_samples,) array (0 = clean, 1 = trojan)
        """
        num_samples = num_samples or self.dataset_config['num_samples']
        clean_ratio = clean_ratio or self.dataset_config['clean_ratio']
        trojan_ratio = trojan_ratio or self.dataset_config['trojan_ratio']
        
        num_clean = int(num_samples * clean_ratio)
        num_trojan = num_samples - num_clean
        
        print(f"Generating dataset: {num_clean} clean + {num_trojan} trojan samples")
        
        features_list = []
        labels_list = []
        
        # Generate clean samples
        print("Generating clean simulations...")
        for _ in tqdm(range(num_clean), desc="Clean samples"):
            sim_results = self._generate_clean_simulation()
            features = self.feature_extractor.extract_features(sim_results)
            features_list.append(features)
            labels_list.append(0)  # Clean label
        
        # Generate trojan-infected samples
        print("Generating trojan-infected simulations...")
        for _ in tqdm(range(num_trojan), desc="Trojan samples"):
            sim_results, _ = self._generate_trojan_simulation()
            features = self.feature_extractor.extract_features(sim_results)
            features_list.append(features)
            labels_list.append(1)  # Trojan label
        
        # Convert to numpy arrays
        features = np.array(features_list)
        labels = np.array(labels_list)
        
        # Normalize features
        if self.feature_config['normalize']:
            features = self.feature_extractor.fit_transform(features)
        
        return features, labels
    
    def split_dataset(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split dataset into train/validation/test sets.
        
        Args:
            features: Feature matrix (samples, features)
            labels: Label array (samples,)
        
        Returns:
            Dictionary with keys 'train', 'val', 'test'
            Each value is (features, labels) tuple
        """
        train_split = self.dataset_config['train_split']
        val_split = self.dataset_config['val_split']
        test_split = self.dataset_config['test_split']
        
        # Shuffle data
        indices = np.random.permutation(len(features))
        features = features[indices]
        labels = labels[indices]
        
        # Calculate split indices
        num_samples = len(features)
        train_end = int(num_samples * train_split)
        val_end = train_end + int(num_samples * val_split)
        
        # Split
        train_features = features[:train_end]
        train_labels = labels[:train_end]
        
        val_features = features[train_end:val_end]
        val_labels = labels[train_end:val_end]
        
        test_features = features[val_end:]
        test_labels = labels[val_end:]
        
        return {
            'train': (train_features, train_labels),
            'val': (val_features, val_labels),
            'test': (test_features, test_labels)
        }
    
    def save_dataset(self, features: np.ndarray, labels: np.ndarray,
                    filepath: str):
        """
        Save dataset to file.
        
        Args:
            features: Feature matrix
            labels: Label array
            filepath: Path to save dataset (.npz file)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez_compressed(
            filepath,
            features=features,
            labels=labels,
            config=self.config
        )
        
        print(f"Saved dataset to {filepath}")
    
    def load_dataset(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load dataset from file.
        
        Args:
            filepath: Path to dataset file (.npz)
        
        Returns:
            Tuple of (features, labels)
        """
        data = np.load(filepath, allow_pickle=True)
        features = data['features']
        labels = data['labels']
        
        return features, labels
    
    def generate_and_save(self, output_path: Optional[str] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate dataset, split it, and save to disk.
        
        Args:
            output_path: Optional output directory (None = use config)
        
        Returns:
            Dictionary with train/val/test splits
        """
        # Generate dataset
        features, labels = self.generate_dataset()
        
        # Split dataset
        splits = self.split_dataset(features, labels)
        
        # Save splits
        if output_path is None:
            output_path = Path(self.dataset_config['data_dir'])
        else:
            output_path = Path(output_path)
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        for split_name, (split_features, split_labels) in splits.items():
            filepath = output_path / f"{split_name}_dataset.npz"
            self.save_dataset(split_features, split_labels, filepath)
        
        # Also save full dataset
        full_filepath = output_path / "full_dataset.npz"
        self.save_dataset(features, labels, full_filepath)
        
        print(f"\nDataset generation complete!")
        print(f"  Train: {len(splits['train'][0])} samples")
        print(f"  Val:   {len(splits['val'][0])} samples")
        print(f"  Test:  {len(splits['test'][0])} samples")
        
        return splits

