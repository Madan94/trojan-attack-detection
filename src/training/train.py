"""
Training scripts for hardware trojan detection models.
Supports training both autoencoder and classifier models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from tqdm import tqdm
import numpy as np

from ..models.autoencoder import Autoencoder, create_autoencoder
from ..models.classifier import MLPClassifier, create_classifier
from ..dataset.loader import create_dataloader


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Validation loss
        
        Returns:
            True if should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def train_autoencoder(model: Autoencoder,
                     train_loader: DataLoader,
                     val_loader: DataLoader,
                     config: dict,
                     device: str = 'cpu',
                     model_dir: str = 'outputs/models') -> Dict[str, List[float]]:
    """
    Train autoencoder model.
    
    Args:
        model: Autoencoder model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        device: Device to train on ('cpu' or 'cuda')
        model_dir: Directory to save model
    
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.get('early_stopping_patience', 10)
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    num_epochs = config.get('epochs', 100)
    best_val_loss = float('inf')
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Training autoencoder for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for features, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            features = features.to(device)
            
            # Forward pass
            reconstructed = model(features)
            loss = criterion(reconstructed, features)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for features, _ in val_loader:
                features = features.to(device)
                reconstructed = model(features)
                loss = criterion(reconstructed, features)
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Record history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
            }, model_dir / 'autoencoder_best.pth')
        
        # Early stopping
        if early_stopping(avg_val_loss):
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    checkpoint = torch.load(model_dir / 'autoencoder_best.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model with validation loss: {checkpoint['val_loss']:.6f}")
    
    return history


def train_classifier(model: nn.Module,
                    train_loader: DataLoader,
                    val_loader: DataLoader,
                    config: dict,
                    device: str = 'cpu',
                    model_dir: str = 'outputs/models') -> Dict[str, List[float]]:
    """
    Train classifier model.
    
    Args:
        model: Classifier model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        device: Device to train on
        model_dir: Directory to save model
    
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.get('early_stopping_patience', 10)
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    num_epochs = config.get('epochs', 100)
    best_val_loss = float('inf')
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Training classifier for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_batches = 0
        
        for features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            features = features.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        train_acc = 100.0 * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_batches = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        val_acc = 100.0 * val_correct / val_total
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Record history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Train Acc = {train_acc:.2f}%, "
              f"Val Loss = {avg_val_loss:.6f}, Val Acc = {val_acc:.2f}%")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'val_acc': val_acc,
            }, model_dir / 'classifier_best.pth')
        
        # Early stopping
        if early_stopping(avg_val_loss):
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    checkpoint = torch.load(model_dir / 'classifier_best.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model with validation loss: {checkpoint['val_loss']:.6f}, "
          f"validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    return history

