import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import yaml
import os
from tqdm import tqdm

from utils.data_loader import QualityInspectionDataset
from models.supervised_model import create_supervised_model
from models.autoencoder import create_autoencoder

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

def train_supervised():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((config['data']['img_size'], config['data']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='train',
        transform=transform
    )
    
    val_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='val',
        transform=transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False
    )
    
    # Initialize model, loss, and optimizer
    model = create_supervised_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['supervised_model']['learning_rate'])
    
    # Training loop
    best_accuracy = 0.0
    for epoch in range(config['supervised_model']['epochs']):
        model.train()
        running_loss = 0.0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['supervised_model']['epochs']}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%")
        
        # Save best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), config['supervised_model']['model_save_path'])
            print(f"Saved new best model with accuracy: {accuracy:.2f}%")
    
    print(f"Training completed. Best accuracy: {best_accuracy:.2f}%")

def train_autoencoder():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((config['data']['img_size'], config['data']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets (only good samples for autoencoder)
    train_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='train',
        transform=transform,
        use_only_good=True
    )
    
    val_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='val',
        transform=transform,
        use_only_good=True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False
    )
    
    # Initialize model, loss, and optimizer
    model = create_autoencoder(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['autoencoder']['learning_rate'])
    
    # Training loop
    best_loss = float('inf')
    for epoch in range(config['autoencoder']['epochs']):
        model.train()
        running_loss = 0.0
        
        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['autoencoder']['epochs']}"):
            images = images.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                outputs = model(images)
                loss = criterion(outputs, images)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1}, Train Loss: {running_loss/len(train_loader):.6f}, Val Loss: {val_loss:.6f}")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), config['autoencoder']['model_save_path'])
            print(f"Saved new best model with validation loss: {val_loss:.6f}")
    
    print(f"Training completed. Best validation loss: {best_loss:.6f}")

if __name__ == '__main__':
    print("Training supervised model...")
    train_supervised()
    
    print("\nTraining autoencoder model...")
    train_autoencoder()