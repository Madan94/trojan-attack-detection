"""
Base class for hardware trojans.
Defines common interface for all trojan types.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
from ..simulation.hardware_graph import HardwareGraph


class BaseTrojan(ABC):
    """Abstract base class for all hardware trojans."""
    
    def __init__(self, name: str, activation_mode: str = 'deterministic',
                 activation_probability: float = 0.3):
        """
        Initialize base trojan.
        
        Args:
            name: Name of the trojan
            activation_mode: 'deterministic', 'probabilistic', or 'both'
            activation_probability: Probability of activation (for probabilistic mode)
        """
        self.name = name
        self.activation_mode = activation_mode
        self.activation_probability = activation_probability
        self.is_active = False
        self.injected = False
        self.target_component = None
        self.modification_params = {}
    
    @abstractmethod
    def inject(self, hardware_graph: HardwareGraph, 
              target_component: Optional[int] = None) -> bool:
        """
        Inject trojan into hardware graph.
        
        Args:
            hardware_graph: Hardware graph to inject into
            target_component: Optional target component ID (None = random)
            
        Returns:
            True if injection successful
        """
        pass
    
    @abstractmethod
    def activate(self, hardware_graph: HardwareGraph, time_step: int) -> bool:
        """
        Check if trojan should activate and activate if conditions met.
        
        Args:
            hardware_graph: Hardware graph
            time_step: Current time step
            
        Returns:
            True if trojan activated
        """
        pass
    
    @abstractmethod
    def modify_behavior(self, hardware_graph: HardwareGraph):
        """
        Modify hardware behavior when trojan is active.
        
        Args:
            hardware_graph: Hardware graph to modify
        """
        pass
    
    def _should_activate_deterministic(self, condition: bool) -> bool:
        """Check deterministic activation."""
        if self.activation_mode in ['deterministic', 'both']:
            return condition
        return False
    
    def _should_activate_probabilistic(self, condition: bool) -> bool:
        """Check probabilistic activation."""
        if self.activation_mode in ['probabilistic', 'both']:
            if condition:
                return np.random.random() < self.activation_probability
        return False
    
    def should_activate(self, condition: bool) -> bool:
        """
        Determine if trojan should activate based on mode.
        
        Args:
            condition: Activation condition (boolean)
            
        Returns:
            True if should activate
        """
        if self.activation_mode == 'deterministic':
            return self._should_activate_deterministic(condition)
        elif self.activation_mode == 'probabilistic':
            return self._should_activate_probabilistic(condition)
        elif self.activation_mode == 'both':
            return (self._should_activate_deterministic(condition) or
                   self._should_activate_probabilistic(condition))
        return False
    
    def get_state(self) -> Dict[str, Any]:
        """Get current trojan state."""
        return {
            'name': self.name,
            'is_active': self.is_active,
            'injected': self.injected,
            'target_component': self.target_component,
            'activation_mode': self.activation_mode,
            'modification_params': self.modification_params
        }

