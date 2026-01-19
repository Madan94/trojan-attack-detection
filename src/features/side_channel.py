"""
Side-channel feature extraction from simulation output.
Extracts power traces, timing variations, and signal anomalies.
"""

import numpy as np
from typing import Dict, List, Optional
from scipy import stats
from scipy.fft import fft


class SideChannelExtractor:
    """Extracts side-channel features from simulation data."""
    
    def __init__(self, power_features: int = 10,
                 timing_features: int = 10,
                 signal_features: int = 30):
        """
        Initialize side-channel feature extractor.
        
        Args:
            power_features: Number of power-related features to extract
            timing_features: Number of timing-related features to extract
            signal_features: Number of signal-related features to extract
        """
        self.power_features = power_features
        self.timing_features = timing_features
        self.signal_features = signal_features
    
    def extract_power_features(self, power_trace: np.ndarray) -> np.ndarray:
        """
        Extract power-related features.
        
        Args:
            power_trace: Power consumption over time (1D or 2D array)
                         2D: (time_steps, components)
                         1D: (time_steps,) - total power
        
        Returns:
            Array of power features
        """
        # Flatten if 2D (sum across components for total power)
        if power_trace.ndim == 2:
            total_power = np.sum(power_trace, axis=1)
        else:
            total_power = power_trace
        
        features = []
        
        # Statistical features
        features.append(np.mean(total_power))
        features.append(np.std(total_power))
        features.append(np.min(total_power))
        features.append(np.max(total_power))
        features.append(np.median(total_power))
        features.append(stats.skew(total_power))
        features.append(stats.kurtosis(total_power))
        
        # Percentiles
        features.append(np.percentile(total_power, 25))
        features.append(np.percentile(total_power, 75))
        features.append(np.percentile(total_power, 90))
        
        # FFT coefficients (frequency domain features)
        if len(total_power) > 1:
            fft_vals = np.abs(fft(total_power))
            # Take first few FFT coefficients
            num_fft_features = min(self.power_features - len(features), len(fft_vals) // 2)
            if num_fft_features > 0:
                features.extend(fft_vals[1:num_fft_features+1].tolist())
        
        # Pad or truncate to desired number of features
        if len(features) < self.power_features:
            features.extend([0.0] * (self.power_features - len(features)))
        else:
            features = features[:self.power_features]
        
        return np.array(features)
    
    def extract_timing_features(self, timing_trace: np.ndarray) -> np.ndarray:
        """
        Extract timing-related features.
        
        Args:
            timing_trace: Timing delays over time (1D or 2D array)
                         2D: (time_steps, edges)
                         1D: (time_steps,) - average timing
        
        Returns:
            Array of timing features
        """
        # Flatten if 2D (average across edges)
        if timing_trace.ndim == 2:
            avg_timing = np.mean(timing_trace, axis=1)
        else:
            avg_timing = timing_trace
        
        features = []
        
        # Statistical features
        features.append(np.mean(avg_timing))
        features.append(np.std(avg_timing))
        features.append(np.min(avg_timing))
        features.append(np.max(avg_timing))
        features.append(np.median(avg_timing))
        
        # Timing variations (jitter)
        if len(avg_timing) > 1:
            variations = np.diff(avg_timing)
            features.append(np.mean(np.abs(variations)))
            features.append(np.std(variations))
            features.append(np.max(np.abs(variations)))
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # Percentiles
        features.append(np.percentile(avg_timing, 25))
        features.append(np.percentile(avg_timing, 75))
        
        # Pad or truncate to desired number of features
        if len(features) < self.timing_features:
            features.extend([0.0] * (self.timing_features - len(features)))
        else:
            features = features[:self.timing_features]
        
        return np.array(features)
    
    def extract_signal_features(self, signal_trace: np.ndarray,
                               component_states: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Extract signal-related features.
        
        Args:
            signal_trace: Signal values over time (1D or 2D array)
                         2D: (time_steps, edges)
                         1D: (time_steps,) - average signal
            component_states: Component states over time (optional)
        
        Returns:
            Array of signal features
        """
        # Flatten if 2D (average across edges)
        if signal_trace.ndim == 2:
            avg_signal = np.mean(signal_trace, axis=1)
        else:
            avg_signal = signal_trace
        
        features = []
        
        # Statistical features
        features.append(np.mean(avg_signal))
        features.append(np.std(avg_signal))
        features.append(np.min(avg_signal))
        features.append(np.max(avg_signal))
        features.append(np.median(avg_signal))
        features.append(stats.skew(avg_signal))
        features.append(stats.kurtosis(avg_signal))
        
        # Signal transitions (switching activity)
        if len(avg_signal) > 1:
            transitions = np.diff(avg_signal)
            features.append(np.sum(np.abs(transitions) > 0.1))  # Number of significant transitions
            features.append(np.mean(np.abs(transitions)))
            features.append(np.std(transitions))
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # Anomaly detection features
        # Count values outside normal range (mean ± 2*std)
        mean_val = np.mean(avg_signal)
        std_val = np.std(avg_signal)
        if std_val > 0:
            anomalies = np.sum(np.abs(avg_signal - mean_val) > 2 * std_val)
            features.append(anomalies / len(avg_signal))  # Anomaly rate
        else:
            features.append(0.0)
        
        # Value distribution features
        features.append(np.percentile(avg_signal, 10))
        features.append(np.percentile(avg_signal, 25))
        features.append(np.percentile(avg_signal, 50))
        features.append(np.percentile(avg_signal, 75))
        features.append(np.percentile(avg_signal, 90))
        
        # Cross-correlation with component states (if available)
        if component_states is not None:
            if component_states.ndim == 2:
                avg_states = np.mean(component_states, axis=1)
            else:
                avg_states = component_states
            
            if len(avg_states) == len(avg_signal):
                correlation = np.corrcoef(avg_signal, avg_states)[0, 1]
                features.append(correlation if not np.isnan(correlation) else 0.0)
            else:
                features.append(0.0)
        else:
            features.append(0.0)
        
        # Additional signal quality metrics
        # Signal-to-noise ratio estimate
        if len(avg_signal) > 1:
            signal_power = np.mean(avg_signal ** 2)
            noise_estimate = np.var(np.diff(avg_signal))
            if noise_estimate > 0:
                snr_estimate = signal_power / noise_estimate
                features.append(np.log10(snr_estimate + 1e-10))
            else:
                features.append(0.0)
        else:
            features.append(0.0)
        
        # Zero-crossing rate
        if len(avg_signal) > 1:
            zero_crossings = np.sum(np.diff(np.sign(avg_signal - np.mean(avg_signal))) != 0)
            features.append(zero_crossings / len(avg_signal))
        else:
            features.append(0.0)
        
        # Energy features
        features.append(np.sum(avg_signal ** 2))  # Signal energy
        features.append(np.sum(np.abs(avg_signal)))  # Total variation
        
        # Pad or truncate to desired number of features
        if len(features) < self.signal_features:
            features.extend([0.0] * (self.signal_features - len(features)))
        else:
            features = features[:self.signal_features]
        
        return np.array(features)
    
    def extract_all_features(self, simulation_results: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract all side-channel features from simulation results.
        
        Args:
            simulation_results: Dictionary with keys:
                - power_trace: (time_steps, components)
                - timing_trace: (time_steps, edges)
                - signal_trace: (time_steps, edges)
                - component_states: (time_steps, components)
        
        Returns:
            Combined feature vector
        """
        power_features = self.extract_power_features(simulation_results['power_trace'])
        timing_features = self.extract_timing_features(simulation_results['timing_trace'])
        signal_features = self.extract_signal_features(
            simulation_results['signal_trace'],
            simulation_results.get('component_states')
        )
        
        # Combine all features
        all_features = np.concatenate([power_features, timing_features, signal_features])
        
        return all_features

