"""
Combinational trojan implementation.
Activates based on current signal values (combinational logic).
"""

import numpy as np
from typing import Optional
from .base_trojan import BaseTrojan
from ..simulation.hardware_graph import HardwareGraph
from ..simulation.signal_models import SignalType


class CombinationalTrojan(BaseTrojan):
    """
    Combinational trojan that activates based on current signal values.
    Example: Activates when specific data pattern appears.
    """
    
    def __init__(self, trigger_pattern: float = 0.8,
                 power_modification: float = 0.2,
                 activation_mode: str = 'deterministic',
                 activation_probability: float = 0.3):
        """
        Initialize combinational trojan.
        
        Args:
            trigger_pattern: Signal value threshold that triggers activation
            power_modification: Fraction of power to add when active (0.0 to 1.0)
            activation_mode: 'deterministic', 'probabilistic', or 'both'
            activation_probability: Probability of activation
        """
        super().__init__("CombinationalTrojan", activation_mode, activation_probability)
        self.trigger_pattern = trigger_pattern
        self.power_modification = power_modification
        self.original_power = None
    
    def inject(self, hardware_graph: HardwareGraph,
              target_component: Optional[int] = None) -> bool:
        """
        Inject combinational trojan into hardware graph.
        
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
        
        # Store original power consumption
        self.original_power = hardware_graph.get_component_power(self.target_component)
        
        self.injected = True
        self.modification_params = {
            'trigger_pattern': self.trigger_pattern,
            'power_modification': self.power_modification
        }
        
        return True
    
    def activate(self, hardware_graph: HardwareGraph, time_step: int) -> bool:
        """
        Check if trojan should activate based on current signal values.
        
        Args:
            hardware_graph: Hardware graph
            time_step: Current time step
            
        Returns:
            True if trojan activated
        """
        if not self.injected:
            return False
        
        # Check incoming signals to target component
        incoming_edges = hardware_graph.get_edges_to_component(self.target_component)
        
        for source, target in incoming_edges:
            signal_value = hardware_graph.graph.edges[(source, target)]['value']
            
            # Check if signal value matches trigger pattern
            condition = signal_value >= self.trigger_pattern
            
            if self.should_activate(condition):
                self.is_active = True
                self.modify_behavior(hardware_graph)
                return True
        
        # Deactivate if condition no longer met
        if self.is_active:
            self.is_active = False
        
        return False
    
    def modify_behavior(self, hardware_graph: HardwareGraph):
        """
        Modify hardware behavior when trojan is active.
        Increases power consumption of target component.
        
        Args:
            hardware_graph: Hardware graph to modify
        """
        if not self.is_active or not self.injected:
            return
        
        # Modify power consumption
        current_power = hardware_graph.get_component_power(self.target_component)
        modified_power = current_power * (1.0 + self.power_modification)
        hardware_graph.graph.nodes[self.target_component]['power_consumption'] = modified_power
        
        # Optionally modify signal values
        outgoing_edges = hardware_graph.get_edges_from_component(self.target_component)
        for source, target in outgoing_edges:
            edge_data = hardware_graph.graph.edges[(source, target)]
            # Add small signal modification
            edge_data['value'] *= (1.0 + self.power_modification * 0.1)

