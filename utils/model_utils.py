import torch
import torch.nn as nn
import numpy as np
import os
from datetime import datetime

def initialize_weights(model):
    """
    Initialize model weights
    
    Args:
        model: PyTorch model
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)

def save_model(model, optimizer, epoch, loss, accuracy, path):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch (int): Current epoch
        loss (float): Loss value
        accuracy (float): Accuracy value
        path (str): Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
        'timestamp': datetime.now().isoformat()
    }
    
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")

def load_model(model, optimizer, path):
    """
    Load model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        path (str): Path to checkpoint
    
    Returns:
        tuple: (model, optimizer, epoch, loss, accuracy)
    """
    if not os.path.exists(path):
        print(f"Checkpoint {path} not found. Starting from scratch.")
        return model, optimizer, 0, float('inf'), 0.0
    
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Model loaded from {path} (epoch {checkpoint['epoch']}, "
          f"loss {checkpoint['loss']:.4f}, accuracy {checkpoint['accuracy']:.4f})")
    
    return model, optimizer, checkpoint['epoch'], checkpoint['loss'], checkpoint['accuracy']

def count_parameters(model):
    """
    Count number of trainable parameters in model
    
    Args:
        model: PyTorch model
    
    Returns:
        int: Number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_device():
    """
    Get available device (GPU if available, else CPU)
    
    Returns:
        torch.device: Device
    """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(seed=42):
    """
    Set random seed for reproducibility
    
    Args:
        seed (int): Random seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_accuracy(outputs, labels):
    """
    Calculate accuracy
    
    Args:
        outputs: Model outputs
        labels: Ground truth labels
    
    Returns:
        float: Accuracy
    """
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds))

class EarlyStopping:
    """
    Early stopping to prevent overfitting
    """
    def __init__(self, patience=7, min_delta=0):
        """
        Args:
            patience (int): How many epochs to wait after last time validation loss improved
            min_delta (float): Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            
        return self.early_stop