"""
Antigravity-based simulation environment.
Time-step based execution engine for hardware simulation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .hardware_graph import HardwareGraph


class AntigravityEnv:
    """
    Virtual hardware simulation environment without physical constraints.
    Executes hardware graph over multiple time steps.
    """
    
    def __init__(self, hardware_graph: HardwareGraph,
                 time_steps: int = 1000,
                 sampling_rate: int = 1):
        """
        Initialize simulation environment.
        
        Args:
            hardware_graph: Hardware graph to simulate
            time_steps: Number of simulation time steps
            sampling_rate: Sampling rate (1 = every step, 2 = every other step, etc.)
        """
        self.hardware_graph = hardware_graph
        self.time_steps = time_steps
        self.sampling_rate = sampling_rate
        
        # Storage for simulation data
        self.power_traces = []  # Per-component power over time
        self.timing_traces = []  # Signal timing delays over time
        self.signal_traces = []  # Signal values over time
        self.component_states = []  # Component states over time
    
    def run_simulation(self) -> Dict[str, np.ndarray]:
        """
        Run complete simulation.
        
        Returns:
            Dictionary containing:
            - power_trace: (time_steps, num_components) array
            - timing_trace: (time_steps, num_edges) array
            - signal_trace: (time_steps, num_edges) array
            - component_states: (time_steps, num_components) array
        """
        # Reset storage
        self.power_traces = []
        self.timing_traces = []
        self.signal_traces = []
        self.component_states = []
        
        # Run simulation for each time step
        for t in range(self.time_steps):
            # Propagate signals
            self.hardware_graph.propagate_signals(t)
            
            # Sample data according to sampling rate
            if t % self.sampling_rate == 0:
                # Record power consumption
                power = self.hardware_graph.get_power_trace()
                self.power_traces.append(power)
                
                # Record timing delays
                timing = self.hardware_graph.get_timing_trace()
                self.timing_traces.append(timing)
                
                # Record signal values
                signals = self.hardware_graph.get_signal_trace()
                self.signal_traces.append(signals)
                
                # Record component states
                states = np.array([
                    self.hardware_graph.get_component_state(node)
                    for node in sorted(self.hardware_graph.graph.nodes())
                ])
                self.component_states.append(states)
        
        # Convert to numpy arrays
        results = {
            'power_trace': np.array(self.power_traces),
            'timing_trace': np.array(self.timing_traces),
            'signal_trace': np.array(self.signal_traces),
            'component_states': np.array(self.component_states),
            'time_steps': np.arange(0, self.time_steps, self.sampling_rate)
        }
        
        return results
    
    def get_total_power(self) -> np.ndarray:
        """
        Get total power consumption over time.
        
        Returns:
            Array of total power values (one per sampled time step)
        """
        if len(self.power_traces) == 0:
            return np.array([])
        
        power_array = np.array(self.power_traces)
        return np.sum(power_array, axis=1)
    
    def get_component_power_history(self, component_id: int) -> np.ndarray:
        """
        Get power consumption history for a specific component.
        
        Args:
            component_id: Component ID
            
        Returns:
            Array of power values over time
        """
        if len(self.power_traces) == 0:
            return np.array([])
        
        power_array = np.array(self.power_traces)
        if component_id >= power_array.shape[1]:
            raise ValueError(f"Component ID {component_id} out of range")
        
        return power_array[:, component_id]
    
    def get_signal_history(self, source: int, target: int) -> Optional[np.ndarray]:
        """
        Get signal value history for a specific edge.
        
        Args:
            source: Source component ID
            target: Target component ID
            
        Returns:
            Array of signal values over time, or None if edge doesn't exist
        """
        if (source, target) not in self.hardware_graph.graph.edges():
            return None
        
        # Find edge index
        edges = sorted(self.hardware_graph.graph.edges())
        try:
            edge_idx = edges.index((source, target))
        except ValueError:
            return None
        
        if len(self.signal_traces) == 0:
            return np.array([])
        
        signal_array = np.array(self.signal_traces)
        if edge_idx >= signal_array.shape[1]:
            return None
        
        return signal_array[:, edge_idx]
    
    def reset(self):
        """Reset simulation state."""
        self.power_traces = []
        self.timing_traces = []
        self.signal_traces = []
        self.component_states = []
        
        # Reset hardware graph states
        for node in self.hardware_graph.graph.nodes():
            self.hardware_graph.graph.nodes[node]['state'] = 0.0
            self.hardware_graph.graph.nodes[node]['power_consumption'] = 0.0

