"""
Hardware graph modeling using NetworkX.
Represents hardware components as nodes and signals as edges.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from .signal_models import SignalType, SignalPropagation, PowerModel


class HardwareGraph:
    """Represents hardware system as a directed graph."""
    
    def __init__(self, num_components: int = 15):
        """
        Initialize hardware graph.
        
        Args:
            num_components: Number of hardware components
        """
        self.graph = nx.DiGraph()
        self.num_components = num_components
        self.signal_propagation = SignalPropagation()
        self.power_model = PowerModel()
        self.component_types = ['CPU', 'Memory', 'Sensor', 'Actuator', 'IO', 'Clock']
        
        # Initialize components
        self._initialize_components()
        self._initialize_signals()
    
    def _initialize_components(self):
        """Initialize hardware components as graph nodes."""
        for i in range(self.num_components):
            # Assign component types
            comp_type = np.random.choice(self.component_types)
            
            # Component properties
            self.graph.add_node(i, 
                               component_type=comp_type,
                               state=0.0,  # Current state value
                               power_consumption=0.0,
                               timing_delay=0.0,
                               activity_level=np.random.uniform(0.3, 1.0))
    
    def _initialize_signals(self):
        """Initialize signal connections between components."""
        # Create a connected graph structure
        # Each component connects to 2-4 other components
        for node in self.graph.nodes():
            num_connections = np.random.randint(2, 5)
            targets = np.random.choice(
                [n for n in self.graph.nodes() if n != node],
                size=min(num_connections, self.num_components - 1),
                replace=False
            )
            
            for target in targets:
                # Random signal type
                signal_type = np.random.choice(list(SignalType))
                
                # Signal properties
                self.graph.add_edge(node, target,
                                   signal_type=signal_type,
                                   value=0.0,
                                   propagation_delay=0.0,
                                   distance=np.random.uniform(0.5, 2.0))
    
    def add_component(self, component_type: str, 
                     activity_level: float = 0.5) -> int:
        """
        Add a new component to the graph.
        
        Args:
            component_type: Type of component
            activity_level: Activity level (0.0 to 1.0)
            
        Returns:
            Node ID of new component
        """
        node_id = self.num_components
        self.num_components += 1
        
        self.graph.add_node(node_id,
                           component_type=component_type,
                           state=0.0,
                           power_consumption=0.0,
                           timing_delay=0.0,
                           activity_level=activity_level)
        
        return node_id
    
    def add_signal(self, source: int, target: int,
                  signal_type: SignalType = SignalType.DATA,
                  distance: float = 1.0):
        """
        Add a signal connection between components.
        
        Args:
            source: Source component ID
            target: Target component ID
            signal_type: Type of signal
            distance: Propagation distance
        """
        if source not in self.graph.nodes() or target not in self.graph.nodes():
            raise ValueError("Source or target component does not exist")
        
        self.graph.add_edge(source, target,
                           signal_type=signal_type,
                           value=0.0,
                           propagation_delay=0.0,
                           distance=distance)
    
    def propagate_signals(self, time_step: int):
        """
        Propagate signals through the graph for one time step.
        
        Args:
            time_step: Current time step
        """
        # Update component states (simulate activity)
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            # Random state update based on activity
            activity = node_data['activity_level']
            node_data['state'] = np.random.uniform(0, 1) * activity
        
        # Propagate signals along edges
        for source, target, edge_data in self.graph.edges(data=True):
            source_state = self.graph.nodes[source]['state']
            signal_type = edge_data['signal_type']
            distance = edge_data['distance']
            
            # Propagate signal
            propagated_value = self.signal_propagation.propagate(
                source_state, distance, signal_type
            )
            edge_data['value'] = propagated_value
            
            # Update propagation delay
            edge_data['propagation_delay'] = self.signal_propagation.get_delay(
                distance, signal_type
            )
            
            # Update target component state based on incoming signal
            if signal_type in [SignalType.DATA, SignalType.CONTROL]:
                self.graph.nodes[target]['state'] = (
                    self.graph.nodes[target]['state'] * 0.7 + 
                    propagated_value * 0.3
                )
        
        # Update power consumption for each component
        self._update_power_consumption()
    
    def _update_power_consumption(self):
        """Update power consumption for all components."""
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            comp_type = node_data['component_type']
            activity = node_data['activity_level']
            state = node_data['state']
            
            # Calculate power consumption
            base_power = self.power_model.get_power_consumption(
                comp_type, activity
            )
            
            # Add dynamic power based on signal activity
            incoming_edges = list(self.graph.in_edges(node, data=True))
            if len(incoming_edges) > 0:
                signal_activity = sum(
                    edge_data['value'] 
                    for _, _, edge_data in incoming_edges
                ) / len(incoming_edges)
            else:
                signal_activity = 0.0
            
            dynamic_power = self.power_model.get_dynamic_power(
                comp_type, signal_activity
            )
            
            node_data['power_consumption'] = base_power + dynamic_power
    
    def get_power_trace(self) -> np.ndarray:
        """
        Get total power consumption trace.
        
        Returns:
            Array of power values (one per component)
        """
        return np.array([
            self.graph.nodes[node]['power_consumption']
            for node in sorted(self.graph.nodes())
        ])
    
    def get_timing_trace(self) -> np.ndarray:
        """
        Get timing delay trace.
        
        Returns:
            Array of timing delays (one per edge)
        """
        delays = []
        for source, target, edge_data in sorted(self.graph.edges(data=True)):
            delays.append(edge_data['propagation_delay'])
        return np.array(delays)
    
    def get_signal_trace(self, signal_type: Optional[SignalType] = None) -> np.ndarray:
        """
        Get signal value trace.
        
        Args:
            signal_type: Optional filter by signal type
            
        Returns:
            Array of signal values
        """
        signals = []
        for source, target, edge_data in sorted(self.graph.edges(data=True)):
            if signal_type is None or edge_data['signal_type'] == signal_type:
                signals.append(edge_data['value'])
        return np.array(signals)
    
    def get_component_power(self, component_id: int) -> float:
        """Get power consumption for a specific component."""
        return self.graph.nodes[component_id]['power_consumption']
    
    def get_component_state(self, component_id: int) -> float:
        """Get current state of a component."""
        return self.graph.nodes[component_id]['state']
    
    def set_component_state(self, component_id: int, state: float):
        """Set state of a component."""
        self.graph.nodes[component_id]['state'] = state
    
    def get_edges_from_component(self, component_id: int) -> List[Tuple[int, int]]:
        """Get all edges from a component."""
        return list(self.graph.out_edges(component_id))
    
    def get_edges_to_component(self, component_id: int) -> List[Tuple[int, int]]:
        """Get all edges to a component."""
        return list(self.graph.in_edges(component_id))

