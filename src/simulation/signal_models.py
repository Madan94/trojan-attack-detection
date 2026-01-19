"""
Signal models for hardware simulation.
Defines signal types, propagation models, and power consumption models.
"""

from enum import Enum
from typing import Dict, Optional
import numpy as np


class SignalType(Enum):
    """Signal types in hardware system."""
    POWER = "power"
    CLOCK = "clock"
    DATA = "data"
    CONTROL = "control"


class SignalPropagation:
    """Models signal propagation with delays and integrity."""
    
    def __init__(self, base_delay: float = 1.0, noise_level: float = 0.01):
        """
        Initialize signal propagation model.
        
        Args:
            base_delay: Base propagation delay in nanoseconds
            noise_level: Noise level (standard deviation as fraction of signal)
        """
        self.base_delay = base_delay
        self.noise_level = noise_level
    
    def propagate(self, signal_value: float, distance: float = 1.0,
                 signal_type: SignalType = SignalType.DATA) -> float:
        """
        Propagate signal with delay and noise.
        
        Args:
            signal_value: Original signal value
            distance: Propagation distance (affects delay and attenuation)
            signal_type: Type of signal
            
        Returns:
            Propagated signal value
        """
        # Attenuation based on distance
        attenuation = 1.0 / (1.0 + distance * 0.1)
        
        # Add noise
        noise = np.random.normal(0, self.noise_level * abs(signal_value))
        
        # Signal type specific behavior
        if signal_type == SignalType.POWER:
            # Power signals have less noise
            noise *= 0.5
        elif signal_type == SignalType.CLOCK:
            # Clock signals have minimal noise
            noise *= 0.1
        
        propagated = signal_value * attenuation + noise
        
        return propagated
    
    def get_delay(self, distance: float = 1.0, 
                 signal_type: SignalType = SignalType.DATA) -> float:
        """
        Get propagation delay for signal.
        
        Args:
            distance: Propagation distance
            signal_type: Type of signal
            
        Returns:
            Delay in nanoseconds
        """
        # Base delay scales with distance
        delay = self.base_delay * (1.0 + distance * 0.5)
        
        # Signal type specific delays
        if signal_type == SignalType.CLOCK:
            delay *= 0.8  # Clock signals propagate faster
        elif signal_type == SignalType.POWER:
            delay *= 1.2  # Power signals have more delay
        
        return delay


class PowerModel:
    """Models power consumption for different component types."""
    
    # Power consumption ranges (in milliwatts) for different component types
    POWER_RANGES = {
        'CPU': (50, 100),
        'Memory': (10, 30),
        'Sensor': (1, 5),
        'Actuator': (20, 50),
        'IO': (5, 15),
        'Clock': (1, 3),
    }
    
    # Base power consumption
    BASE_POWER = {
        'CPU': 50.0,
        'Memory': 15.0,
        'Sensor': 2.0,
        'Actuator': 30.0,
        'IO': 8.0,
        'Clock': 1.5,
    }
    
    @classmethod
    def get_power_consumption(cls, component_type: str, 
                             activity_level: float = 1.0,
                             base_power_range: Optional[tuple] = None) -> float:
        """
        Get power consumption for a component.
        
        Args:
            component_type: Type of component
            activity_level: Activity level (0.0 to 1.0)
            base_power_range: Optional custom power range (min, max)
            
        Returns:
            Power consumption in milliwatts
        """
        if base_power_range is None:
            if component_type not in cls.POWER_RANGES:
                # Default for unknown types
                power_range = (1, 10)
            else:
                power_range = cls.POWER_RANGES[component_type]
        else:
            power_range = base_power_range
        
        # Base power scales with activity
        min_power, max_power = power_range
        base_power = min_power + (max_power - min_power) * activity_level
        
        # Add small random variation
        variation = np.random.normal(0, base_power * 0.05)
        power = max(0.1, base_power + variation)  # Ensure non-negative
        
        return power
    
    @classmethod
    def get_dynamic_power(cls, component_type: str, 
                         signal_activity: float,
                         voltage: float = 3.3) -> float:
        """
        Calculate dynamic power consumption based on signal activity.
        
        Args:
            component_type: Type of component
            signal_activity: Signal switching activity (0.0 to 1.0)
            voltage: Operating voltage in volts
            
        Returns:
            Dynamic power consumption in milliwatts
        """
        # Base capacitance (fF) varies by component type
        capacitance = {
            'CPU': 100.0,
            'Memory': 50.0,
            'Sensor': 10.0,
            'Actuator': 30.0,
            'IO': 20.0,
            'Clock': 5.0,
        }.get(component_type, 15.0)
        
        # Dynamic power = 0.5 * C * V^2 * f * activity
        # Simplified: assume frequency = 100 MHz
        frequency = 100e6  # 100 MHz
        dynamic_power = 0.5 * capacitance * (voltage ** 2) * frequency * signal_activity
        dynamic_power *= 1e-3  # Convert to milliwatts
        
        return dynamic_power

