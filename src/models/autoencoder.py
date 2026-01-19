"""
Autoencoder model for anomaly detection.
Trains on clean data and detects trojans as reconstruction errors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    """
    Autoencoder for hardware trojan anomaly detection.
    Encoder: Input → Hidden layers → Latent
    Decoder: Latent → Hidden layers → Output
    """
    
    def __init__(self, input_dim: int = 50,
                 hidden_dims: list = [64, 32, 16],
                 latent_dim: int = 16,
                 dropout: float = 0.1):
        """
        Initialize autoencoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions for encoder/decoder
            latent_dim: Latent space dimension
            dropout: Dropout probability
        """
        super(Autoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        
        # Encoder layers
        encoder_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Latent layer
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        encoder_layers.append(nn.ReLU())
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder layers (symmetric to encoder)
        decoder_layers = []
        prev_dim = latent_dim
        
        # Reverse hidden dims for decoder
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Sigmoid())  # Normalize output to [0, 1] if features are normalized
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        """
        Forward pass through autoencoder.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Reconstructed features (batch_size, input_dim)
        """
        # Encode
        latent = self.encoder(x)
        
        # Decode
        reconstructed = self.decoder(latent)
        
        return reconstructed
    
    def encode(self, x):
        """
        Encode input to latent space.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Latent representation (batch_size, latent_dim)
        """
        return self.encoder(x)
    
    def decode(self, z):
        """
        Decode latent representation to features.
        
        Args:
            z: Latent representation (batch_size, latent_dim)
        
        Returns:
            Reconstructed features (batch_size, input_dim)
        """
        return self.decoder(z)
    
    def compute_reconstruction_error(self, x, reconstructed=None):
        """
        Compute reconstruction error (MSE).
        
        Args:
            x: Original input features
            reconstructed: Reconstructed features (optional, computed if None)
        
        Returns:
            Reconstruction error per sample (batch_size,)
        """
        if reconstructed is None:
            reconstructed = self.forward(x)
        
        # Mean squared error per sample
        mse = F.mse_loss(reconstructed, x, reduction='none')
        mse_per_sample = torch.mean(mse, dim=1)
        
        return mse_per_sample
    
    def detect_anomaly(self, x, threshold: float = 0.1):
        """
        Detect anomalies (trojans) based on reconstruction error.
        
        Args:
            x: Input features (batch_size, input_dim)
            threshold: Reconstruction error threshold
        
        Returns:
            Tuple of (is_anomaly: bool tensor, error: float tensor)
        """
        reconstruction_error = self.compute_reconstruction_error(x)
        is_anomaly = reconstruction_error > threshold
        
        return is_anomaly, reconstruction_error


def create_autoencoder(input_dim: int, config: dict) -> Autoencoder:
    """
    Create autoencoder from configuration.
    
    Args:
        input_dim: Input feature dimension
        config: Configuration dictionary with model parameters
    
    Returns:
        Autoencoder model
    """
    return Autoencoder(
        input_dim=input_dim,
        hidden_dims=config.get('hidden_dims', [64, 32, 16]),
        latent_dim=config.get('latent_dim', 16),
        dropout=config.get('dropout', 0.1)
    )

