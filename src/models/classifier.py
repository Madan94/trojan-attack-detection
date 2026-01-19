"""
Supervised classification models for hardware trojan detection.
Includes MLP and CNN architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPClassifier(nn.Module):
    """
    Multi-layer perceptron classifier for binary classification.
    Clean (0) vs Trojan-infected (1).
    """
    
    def __init__(self, input_dim: int = 50,
                 hidden_dims: list = [128, 64, 32],
                 dropout: float = 0.3,
                 num_classes: int = 2):
        """
        Initialize MLP classifier.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            num_classes: Number of output classes (default: 2 for binary)
        """
        super(MLPClassifier, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass through classifier.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        return self.classifier(x)
    
    def predict_proba(self, x):
        """
        Get class probabilities.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Class probabilities (batch_size, num_classes)
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x):
        """
        Get class predictions.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Predicted classes (batch_size,)
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class CNNClassifier(nn.Module):
    """
    1D CNN classifier for time-series data.
    Useful if using raw traces instead of extracted features.
    """
    
    def __init__(self, input_channels: int = 1,
                 num_filters: list = [32, 64, 128],
                 kernel_sizes: list = [3, 3, 3],
                 hidden_dims: list = [128, 64],
                 dropout: float = 0.3,
                 num_classes: int = 2,
                 sequence_length: int = 1000):
        """
        Initialize CNN classifier.
        
        Args:
            input_channels: Number of input channels
            num_filters: Number of filters per convolutional layer
            kernel_sizes: Kernel sizes for each layer
            hidden_dims: Hidden layer dimensions for MLP head
            dropout: Dropout probability
            num_classes: Number of output classes
            sequence_length: Input sequence length
        """
        super(CNNClassifier, self).__init__()
        
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        
        # Convolutional layers
        conv_layers = []
        prev_channels = input_channels
        
        for num_filter, kernel_size in zip(num_filters, kernel_sizes):
            conv_layers.append(nn.Conv1d(prev_channels, num_filter, kernel_size, padding=kernel_size//2))
            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.MaxPool1d(2))
            conv_layers.append(nn.Dropout(dropout))
            prev_channels = num_filter
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Calculate flattened size after convolutions
        # Simplified: assume sequence_length is reduced by 2^len(num_filters)
        reduction_factor = 2 ** len(num_filters)
        flattened_size = (sequence_length // reduction_factor) * prev_channels
        
        # MLP head
        mlp_layers = []
        prev_dim = flattened_size
        
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(prev_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        mlp_layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp_head = nn.Sequential(*mlp_layers)
    
    def forward(self, x):
        """
        Forward pass through CNN.
        
        Args:
            x: Input sequences (batch_size, channels, sequence_length)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        # Convolutional layers
        x = self.conv_layers(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # MLP head
        x = self.mlp_head(x)
        
        return x
    
    def predict_proba(self, x):
        """Get class probabilities."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x):
        """Get class predictions."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


def create_classifier(input_dim: int, model_type: str = 'mlp', config: dict = None) -> nn.Module:
    """
    Create classifier from configuration.
    
    Args:
        input_dim: Input feature dimension
        model_type: 'mlp' or 'cnn'
        config: Configuration dictionary with model parameters
    
    Returns:
        Classifier model
    """
    if config is None:
        config = {}
    
    if model_type.lower() == 'mlp':
        return MLPClassifier(
            input_dim=input_dim,
            hidden_dims=config.get('hidden_dims', [128, 64, 32]),
            dropout=config.get('dropout', 0.3),
            num_classes=2
        )
    elif model_type.lower() == 'cnn':
        return CNNClassifier(
            input_channels=config.get('input_channels', 1),
            num_filters=config.get('num_filters', [32, 64, 128]),
            kernel_sizes=config.get('kernel_sizes', [3, 3, 3]),
            hidden_dims=config.get('hidden_dims', [128, 64]),
            dropout=config.get('dropout', 0.3),
            num_classes=2,
            sequence_length=config.get('sequence_length', 1000)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

