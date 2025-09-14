import torch
from torchvision import transforms
from PIL import Image
import io
import yaml
import numpy as np

from models.supervised_model import create_supervised_model
from models.autoencoder import create_autoencoder

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Define transformations
transform = transforms.Compose([
    transforms.Resize((config['data']['img_size'], config['data']['img_size'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load models
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Supervised model
supervised_model = create_supervised_model(device)
supervised_model.load_state_dict(torch.load(
    config['supervised_model']['model_save_path'], 
    map_location=device
))
supervised_model.eval()

# Autoencoder model
autoencoder_model = create_autoencoder(device)
autoencoder_model.load_state_dict(torch.load(
    config['autoencoder']['model_save_path'], 
    map_location=device
))
autoencoder_model.eval()

def predict_supervised(image_bytes):
    """Predict using supervised model"""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = supervised_model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
    
    return prediction.item(), confidence.item()

def predict_autoencoder(image_bytes):
    """Predict using autoencoder model"""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        reconstructed = autoencoder_model(image_tensor)
        loss = torch.nn.functional.mse_loss(reconstructed, image_tensor)
    
    # Convert to anomaly score (0-1 range)
    anomaly_score = min(loss.item() / config['autoencoder']['threshold'], 1.0)
    is_defective = anomaly_score > 0.5
    
    return anomaly_score, is_defective