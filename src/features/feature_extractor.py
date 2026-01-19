"""
Feature extractor for converting simulation output to ML-ready vectors.
Handles normalization, batching, and feature vector generation.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.preprocessing import StandardScaler
from .side_channel import SideChannelExtractor


class FeatureExtractor:
    """Converts raw simulation output to ML-ready feature vectors."""
    
    def __init__(self, power_features: int = 10,
                 timing_features: int = 10,
                 signal_features: int = 30,
                 normalize: bool = True):
        """
        Initialize feature extractor.
        
        Args:
            power_features: Number of power features
            timing_features: Number of timing features
            signal_features: Number of signal features
            normalize: Whether to normalize features
        """
        self.side_channel_extractor = SideChannelExtractor(
            power_features, timing_features, signal_features
        )
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.is_fitted = False
    
    def extract_features(self, simulation_results: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract features from single simulation result.
        
        Args:
            simulation_results: Simulation output dictionary
        
        Returns:
            Feature vector (1D array)
        """
        features = self.side_channel_extractor.extract_all_features(simulation_results)
        return features
    
    def extract_batch(self, simulation_results_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        """
        Extract features from multiple simulations.
        
        Args:
            simulation_results_list: List of simulation output dictionaries
        
        Returns:
            Feature matrix (samples, features)
        """
        features_list = []
        
        for sim_results in simulation_results_list:
            features = self.extract_features(sim_results)
            features_list.append(features)
        
        feature_matrix = np.array(features_list)
        return feature_matrix
    
    def fit_scaler(self, feature_matrix: np.ndarray):
        """
        Fit the scaler on training data.
        
        Args:
            feature_matrix: Feature matrix (samples, features)
        """
        if self.normalize and self.scaler is not None:
            self.scaler.fit(feature_matrix)
            self.is_fitted = True
    
    def transform_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Normalize features using fitted scaler.
        
        Args:
            feature_matrix: Feature matrix (samples, features)
        
        Returns:
            Normalized feature matrix
        """
        if not self.normalize or self.scaler is None:
            return feature_matrix
        
        if not self.is_fitted:
            # Fit on this data if not already fitted
            self.fit_scaler(feature_matrix)
        
        return self.scaler.transform(feature_matrix)
    
    def fit_transform(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Fit scaler and transform features.
        
        Args:
            feature_matrix: Feature matrix (samples, features)
        
        Returns:
            Normalized feature matrix
        """
        if self.normalize and self.scaler is not None:
            self.fit_scaler(feature_matrix)
            return self.transform_features(feature_matrix)
        return feature_matrix
    
    def get_feature_names(self) -> List[str]:
        """
        Get names of all features.
        
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Power features
        power_names = [
            'power_mean', 'power_std', 'power_min', 'power_max', 'power_median',
            'power_skew', 'power_kurtosis', 'power_p25', 'power_p75', 'power_p90'
        ]
        # Add FFT feature names if needed
        num_fft = max(0, self.side_channel_extractor.power_features - len(power_names))
        for i in range(num_fft):
            power_names.append(f'power_fft_{i+1}')
        feature_names.extend(power_names[:self.side_channel_extractor.power_features])
        
        # Timing features
        timing_names = [
            'timing_mean', 'timing_std', 'timing_min', 'timing_max', 'timing_median',
            'timing_variation_mean', 'timing_variation_std', 'timing_variation_max',
            'timing_p25', 'timing_p75'
        ]
        feature_names.extend(timing_names[:self.side_channel_extractor.timing_features])
        
        # Signal features
        signal_names = [
            'signal_mean', 'signal_std', 'signal_min', 'signal_max', 'signal_median',
            'signal_skew', 'signal_kurtosis', 'signal_transitions_count',
            'signal_transitions_mean', 'signal_transitions_std', 'signal_anomaly_rate',
            'signal_p10', 'signal_p25', 'signal_p50', 'signal_p75', 'signal_p90',
            'signal_state_correlation', 'signal_snr', 'signal_zero_crossing_rate',
            'signal_energy', 'signal_total_variation'
        ]
        # Pad or truncate
        if len(signal_names) < self.side_channel_extractor.signal_features:
            for i in range(len(signal_names), self.side_channel_extractor.signal_features):
                signal_names.append(f'signal_extra_{i}')
        feature_names.extend(signal_names[:self.side_channel_extractor.signal_features])
        
        return feature_names
    
    def get_feature_dim(self) -> int:
        """
        Get dimensionality of feature vectors.
        
        Returns:
            Number of features
        """
        return (self.side_channel_extractor.power_features +
                self.side_channel_extractor.timing_features +
                self.side_channel_extractor.signal_features)

