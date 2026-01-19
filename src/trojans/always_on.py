"""
Always-on trojan implementation.
Continuously modifies behavior without activation conditions.
"""

import numpy as np
from typing import Optional
from .base_trojan import BaseTrojan
from ..simulation.hardware_graph import HardwareGraph


class AlwaysOnTrojan(BaseTrojan):
    """
    Always-on trojan that continuously modifies behavior.
    Simpler but can be harder to detect in some scenarios.
    """
    
    def __init__(self, power_drain: float = 0.15,
                 signal_modification: float = 0.1,
                 timing_modification: float = 0.05):
        """
        Initialize always-on trojan.
        
        Args:
            power_drain: Constant power drain fraction (0.0 to 1.0)
            signal_modification: Fraction to modify signal values
            timing_modification: Fraction to modify timing delays
        """
        # Always-on trojans don't have activation modes
        super().__init__("AlwaysOnTrojan", activation_mode='deterministic', activation_probability=1.0)
        self.power_drain = power_drain
        self.signal_modification = signal_modification
        self.timing_modification = timing_modification
        self.original_power = None
        self.original_timing = {}
    
    def inject(self, hardware_graph: HardwareGraph,
              target_component: Optional[int] = None) -> bool:
        """
        Inject always-on trojan into hardware graph.
        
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
        
        # Store original values
        self.original_power = hardware_graph.get_component_power(self.target_component)
        
        # Store original timing delays
        outgoing_edges = hardware_graph.get_edges_from_component(self.target_component)
        for source, target in outgoing_edges:
            edge_data = hardware_graph.graph.edges[(source, target)]
            self.original_timing[(source, target)] = edge_data['propagation_delay']
        
        # Always-on trojan is immediately active
        self.is_active = True
        
        self.injected = True
        self.modification_params = {
            'power_drain': self.power_drain,
            'signal_modification': self.signal_modification,
            'timing_modification': self.timing_modification
        }
        
        return True
    
    def activate(self, hardware_graph: HardwareGraph, time_step: int) -> bool:
        """
        Always-on trojan is always active.
        
        Args:
            hardware_graph: Hardware graph
            time_step: Current time step
            
        Returns:
            True (always active)
        """
        if not self.injected:
            return False
        
        if not self.is_active:
            self.is_active = True
        
        self.modify_behavior(hardware_graph)
        return True
    
    def modify_behavior(self, hardware_graph: HardwareGraph):
        """
        Continuously modify hardware behavior.
        
        Args:
            hardware_graph: Hardware graph to modify
        """
        if not self.injected:
            return
        
        # Constant power drain
        current_power = hardware_graph.get_component_power(self.target_component)
        if self.original_power is not None:
            # Maintain base power drain
            modified_power = self.original_power * (1.0 + self.power_drain)
            # Add to current power
            hardware_graph.graph.nodes[self.target_component]['power_consumption'] = (
                current_power + modified_power * self.power_drain
            )
        else:
            hardware_graph.graph.nodes[self.target_component]['power_consumption'] = (
                current_power * (1.0 + self.power_drain)
            )
        
        # Modify signal values
        outgoing_edges = hardware_graph.get_edges_from_component(self.target_component)
        for source, target in outgoing_edges:
            edge_data = hardware_graph.graph.edges[(source, target)]
            # Slight signal modification
            edge_data['value'] *= (1.0 + self.signal_modification * np.random.uniform(-0.5, 0.5))
            
            # Modify timing delays
            if (source, target) in self.original_timing:
                original_delay = self.original_timing[(source, target)]
                edge_data['propagation_delay'] = original_delay * (1.0 + self.timing_modification)
            else:
                edge_data['propagation_delay'] *= (1.0 + self.timing_modification)

