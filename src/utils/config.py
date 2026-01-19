"""
Configuration management for hardware trojan detection system.
Loads and validates YAML configuration files.
"""

import yaml
import os
from typing import Dict, Any, List, Optional
from pathlib import Path


class Config:
    """Configuration manager with validation."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to configuration YAML file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._validate_config()
        self._create_output_dirs()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        config_file = Path(self.config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def _validate_config(self):
        """Validate configuration parameters."""
        required_sections = ['simulation', 'trojans', 'features', 'dataset', 
                           'models', 'training', 'visualization', 'paths']
        
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")
        
        # Validate feature dimensions match
        total_features = (
            self.config['features']['power_features'] +
            self.config['features']['timing_features'] +
            self.config['features']['signal_features']
        )
        if total_features != self.config['features']['total_features']:
            print(f"Warning: Total features ({total_features}) doesn't match "
                  f"config total ({self.config['features']['total_features']})")
            self.config['features']['total_features'] = total_features
        
        # Validate model input dimensions
        if self.config['models']['autoencoder']['input_dim'] != total_features:
            self.config['models']['autoencoder']['input_dim'] = total_features
        if self.config['models']['classifier']['input_dim'] != total_features:
            self.config['models']['classifier']['input_dim'] = total_features
        
        # Validate dataset splits sum to 1.0
        split_sum = (
            self.config['dataset']['train_split'] +
            self.config['dataset']['val_split'] +
            self.config['dataset']['test_split']
        )
        if abs(split_sum - 1.0) > 1e-6:
            raise ValueError(f"Dataset splits must sum to 1.0, got {split_sum}")
    
    def _create_output_dirs(self):
        """Create output directories if they don't exist."""
        dirs = [
            self.config['paths']['outputs'],
            self.config['paths']['datasets'],
            self.config['paths']['models'],
            self.config['paths']['plots'],
            self.config['training']['log_dir']
        ]
        
        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dots).
        
        Args:
            key: Configuration key (e.g., 'simulation.num_components')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access."""
        return self.config[key]
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in config."""
        return key in self.config
