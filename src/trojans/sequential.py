"""
Sequential trojan implementation.
Activates after a sequence of events (state machine).
"""

import numpy as np
from typing import List, Optional
from .base_trojan import BaseTrojan
from ..simulation.hardware_graph import HardwareGraph


class SequentialTrojan(BaseTrojan):
    """
    Sequential trojan that activates after a sequence of events.
    Uses a state machine to track previous signal states.
    """
    
    def __init__(self, sequence_length: int = 3,
                 sequence_pattern: Optional[List[float]] = None,
                 power_modification: float = 0.3,
                 activation_mode: str = 'deterministic',
                 activation_probability: float = 0.3):
        """
        Initialize sequential trojan.
        
        Args:
            sequence_length: Length of activation sequence
            sequence_pattern: Optional specific pattern to match (None = random)
            power_modification: Fraction of power to add when active
            activation_mode: 'deterministic', 'probabilistic', or 'both'
            activation_probability: Probability of activation
        """
        super().__init__("SequentialTrojan", activation_mode, activation_probability)
        self.sequence_length = sequence_length
        self.sequence_pattern = sequence_pattern or self._generate_pattern()
        self.power_modification = power_modification
        self.state_history = []  # Track signal states
        self.current_state = 0  # State machine state
        self.original_power = None
    
    def _generate_pattern(self) -> List[float]:
        """Generate random activation pattern."""
        return [np.random.uniform(0.5, 1.0) for _ in range(self.sequence_length)]
    
    def inject(self, hardware_graph: HardwareGraph,
              target_component: Optional[int] = None) -> bool:
        """
        Inject sequential trojan into hardware graph.
        
        Args:
            hardware_graph: Hardware graph to inject into
            target_component: Optional target component ID
        """
        if self.injected:
            return False
        
        # Select target component
        if target_component is None:
            available_nodes = list(hardware_graph.graph.nodes())
            if len(available_nodes) == 0:
                return False
            self.target_component = np.random.choice(available_nodes)
        else:
            if target_component not in hardware_graph.graph.nodes():
                return False
            self.target_component = target_component
        
        # Store original power
        self.original_power = hardware_graph.get_component_power(self.target_component)
        
        # Initialize state
        self.state_history = []
        self.current_state = 0
        
        self.injected = True
        self.modification_params = {
            'sequence_length': self.sequence_length,
            'sequence_pattern': self.sequence_pattern,
            'power_modification': self.power_modification
        }
        
        return True
    
    def activate(self, hardware_graph: HardwareGraph, time_step: int) -> bool:
        """
        Check if trojan should activate based on sequence of events.
        
        Args:
            hardware_graph: Hardware graph
            time_step: Current time step
            
        Returns:
            True if trojan activated
        """
        if not self.injected:
            return False
        
        # Get current signal value
        incoming_edges = hardware_graph.get_edges_to_component(self.target_component)
        if len(incoming_edges) == 0:
            return False
        
        # Use first incoming signal
        source, target = incoming_edges[0]
        current_value = hardware_graph.graph.edges[(source, target)]['value']
        
        # Add to history
        self.state_history.append(current_value)
        
        # Keep only recent history
        if len(self.state_history) > self.sequence_length:
            self.state_history.pop(0)
        
        # Check if sequence matches pattern
        if len(self.state_history) == self.sequence_length:
            # Check if pattern matches (with tolerance)
            matches = True
            for i, (hist_val, pattern_val) in enumerate(zip(self.state_history, self.sequence_pattern)):
                tolerance = 0.2
                if abs(hist_val - pattern_val) > tolerance:
                    matches = False
                    break
            
            if matches and self.should_activate(True):
                self.is_active = True
                self.current_state = self.sequence_length
                self.modify_behavior(hardware_graph)
                return True
        
        # Deactivate if sequence broken
        if self.is_active and len(self.state_history) < self.sequence_length:
            self.is_active = False
            self.current_state = 0
        
        return False
    
    def modify_behavior(self, hardware_graph: HardwareGraph):
        """
        Modify hardware behavior when trojan is active.
        
        Args:
            hardware_graph: Hardware graph to modify
        """
        if not self.is_active or not self.injected:
            return
        
        # Modify power consumption
        current_power = hardware_graph.get_component_power(self.target_component)
        modified_power = current_power * (1.0 + self.power_modification)
        hardware_graph.graph.nodes[self.target_component]['power_consumption'] = modified_power
        
        # Modify timing delays
        outgoing_edges = hardware_graph.get_edges_from_component(self.target_component)
        for source, target in outgoing_edges:
            edge_data = hardware_graph.graph.edges[(source, target)]
            # Increase propagation delay
            edge_data['propagation_delay'] *= (1.0 + self.power_modification * 0.2)

