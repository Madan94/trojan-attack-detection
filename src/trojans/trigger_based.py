"""
Trigger-based trojan implementation.
Activates on specific conditions (thresholds, patterns, timing).
"""

import numpy as np
from typing import Optional, Callable
from .base_trojan import BaseTrojan
from ..simulation.hardware_graph import HardwareGraph


class TriggerBasedTrojan(BaseTrojan):
    """
    Trigger-based trojan that activates on specific conditions.
    Supports time-based and event-based triggers.
    """
    
    def __init__(self, trigger_type: str = 'threshold',
                 trigger_value: float = 0.7,
                 power_modification: float = 0.25,
                 timing_modification: float = 0.15,
                 activation_mode: str = 'deterministic',
                 activation_probability: float = 0.3,
                 time_based: bool = False,
                 trigger_time: Optional[int] = None):
        """
        Initialize trigger-based trojan.
        
        Args:
            trigger_type: Type of trigger ('threshold', 'pattern', 'timing')
            trigger_value: Threshold or pattern value
            power_modification: Fraction of power to modify
            timing_modification: Fraction of timing to modify
            activation_mode: 'deterministic', 'probabilistic', or 'both'
            activation_probability: Probability of activation
            time_based: Whether trigger is time-based
            trigger_time: Time step to trigger (for time-based)
        """
        super().__init__("TriggerBasedTrojan", activation_mode, activation_probability)
        self.trigger_type = trigger_type
        self.trigger_value = trigger_value
        self.power_modification = power_modification
        self.timing_modification = timing_modification
        self.time_based = time_based
        self.trigger_time = trigger_time or np.random.randint(100, 500)
        self.original_power = None
        self.original_timing = {}
    
    def inject(self, hardware_graph: HardwareGraph,
              target_component: Optional[int] = None) -> bool:
        """
        Inject trigger-based trojan into hardware graph.
        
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
        
        self.injected = True
        self.modification_params = {
            'trigger_type': self.trigger_type,
            'trigger_value': self.trigger_value,
            'power_modification': self.power_modification,
            'timing_modification': self.timing_modification,
            'time_based': self.time_based,
            'trigger_time': self.trigger_time
        }
        
        return True
    
    def activate(self, hardware_graph: HardwareGraph, time_step: int) -> bool:
        """
        Check if trojan should activate based on trigger conditions.
        
        Args:
            hardware_graph: Hardware graph
            time_step: Current time step
            
        Returns:
            True if trojan activated
        """
        if not self.injected:
            return False
        
        condition = False
        
        # Time-based trigger
        if self.time_based:
            condition = (time_step >= self.trigger_time)
        else:
            # Event-based triggers
            if self.trigger_type == 'threshold':
                # Trigger when signal exceeds threshold
                incoming_edges = hardware_graph.get_edges_to_component(self.target_component)
                for source, target in incoming_edges:
                    signal_value = hardware_graph.graph.edges[(source, target)]['value']
                    if signal_value >= self.trigger_value:
                        condition = True
                        break
            
            elif self.trigger_type == 'pattern':
                # Trigger when component state matches pattern
                component_state = hardware_graph.get_component_state(self.target_component)
                condition = abs(component_state - self.trigger_value) < 0.1
            
            elif self.trigger_type == 'timing':
                # Trigger when timing delay exceeds threshold
                incoming_edges = hardware_graph.get_edges_to_component(self.target_component)
                for source, target in incoming_edges:
                    delay = hardware_graph.graph.edges[(source, target)]['propagation_delay']
                    if delay >= self.trigger_value:
                        condition = True
                        break
        
        if self.should_activate(condition):
            self.is_active = True
            self.modify_behavior(hardware_graph)
            return True
        
        # Deactivate if condition no longer met (for non-time-based)
        if self.is_active and not self.time_based:
            self.is_active = False
        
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
            if (source, target) in self.original_timing:
                original_delay = self.original_timing[(source, target)]
                edge_data['propagation_delay'] = original_delay * (1.0 + self.timing_modification)
            
            # Also modify signal values
            edge_data['value'] *= (1.0 + self.power_modification * 0.05)

