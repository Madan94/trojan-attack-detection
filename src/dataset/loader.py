"""
Dataset loader for hardware trojan detection.
Handles loading and batching of datasets for training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional
from pathlib import Path


class HardwareTrojanDataset(Dataset):
    """PyTorch dataset for hardware trojan detection."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Initialize dataset.
        
        Args:
            features: Feature matrix (samples, features)
            labels: Label array (samples,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Tuple of (features, label)
        """
        return self.features[idx], self.labels[idx]


def load_dataset(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset from .npz file.
    
    Args:
        filepath: Path to dataset file
    
    Returns:
        Tuple of (features, labels)
    """
    data = np.load(filepath, allow_pickle=True)
    features = data['features']
    labels = data['labels']
    
    return features, labels


def create_dataloader(features: np.ndarray, labels: np.ndarray,
                     batch_size: int = 32,
                     shuffle: bool = True,
                     num_workers: int = 0) -> DataLoader:
    """
    Create PyTorch DataLoader from features and labels.
    
    Args:
        features: Feature matrix (samples, features)
        labels: Label array (samples,)
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
    
    Returns:
        DataLoader instance
    """
    dataset = HardwareTrojanDataset(features, labels)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    
    return dataloader


def load_splits(data_dir: str) -> dict:
    """
    Load train/val/test splits from directory.
    
    Args:
        data_dir: Directory containing dataset files
    
    Returns:
        Dictionary with keys 'train', 'val', 'test'
        Each value is (features, labels) tuple
    """
    data_dir = Path(data_dir)
    
    splits = {}
    for split_name in ['train', 'val', 'test']:
        filepath = data_dir / f"{split_name}_dataset.npz"
        if filepath.exists():
            features, labels = load_dataset(str(filepath))
            splits[split_name] = (features, labels)
        else:
            print(f"Warning: {filepath} not found")
    
    return splits


def augment_data(features: np.ndarray, labels: np.ndarray,
                noise_level: float = 0.01,
                num_augmented: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augment dataset with noise injection.
    
    Args:
        features: Feature matrix
        labels: Label array
        noise_level: Standard deviation of noise to add
        num_augmented: Number of augmented samples to generate
    
    Returns:
        Tuple of (augmented_features, augmented_labels)
    """
    if num_augmented == 0:
        return features, labels
    
    # Generate augmented samples
    augmented_features = []
    augmented_labels = []
    
    for _ in range(num_augmented):
        # Randomly select a sample
        idx = np.random.randint(0, len(features))
        sample = features[idx].copy()
        label = labels[idx]
        
        # Add noise
        noise = np.random.normal(0, noise_level, size=sample.shape)
        augmented_sample = sample + noise
        
        augmented_features.append(augmented_sample)
        augmented_labels.append(label)
    
    # Combine original and augmented
    all_features = np.vstack([features, np.array(augmented_features)])
    all_labels = np.hstack([labels, np.array(augmented_labels)])
    
    return all_features, all_labels

