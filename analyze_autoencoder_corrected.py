import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import yaml
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from utils.data_loader import QualityInspectionDataset
from models.autoencoder import create_autoencoder
from torchvision import transforms

def analyze_autoencoder_threshold_corrected():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load autoencoder
    autoencoder = create_autoencoder(device)
    autoencoder.load_state_dict(torch.load(config['autoencoder']['model_save_path'], map_location=device))
    autoencoder.eval()
    
    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((config['data']['img_size'], config['data']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Use VALIDATION set for threshold determination (not test set!)
    print("Using VALIDATION set for threshold optimization...")
    val_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='val',
        transform=transform,
        use_only_good=False  # Include both good and defective
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=32, 
        shuffle=False
    )
    
    # Calculate reconstruction errors on validation set
    reconstruction_errors = []
    true_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            reconstructions = autoencoder(images)
            
            # Calculate MSE loss per image
            error = torch.mean((reconstructions - images) ** 2, dim=[1, 2, 3])
            reconstruction_errors.extend(error.cpu().numpy())
            true_labels.extend(labels.numpy())
    
    reconstruction_errors = np.array(reconstruction_errors)
    true_labels = np.array(true_labels)
    
    # Calculate ROC curve to find optimal threshold
    fpr, tpr, thresholds = roc_curve(true_labels, reconstruction_errors)
    roc_auc = auc(fpr, tpr)
    
    # Find optimal threshold (Youden's J statistic)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"Current threshold in config: {config['autoencoder']['threshold']}")
    print(f"Optimal threshold from VALIDATION set: {optimal_threshold:.6f}")
    print(f"ROC AUC on validation set: {roc_auc:.4f}")
    
    # Now evaluate on TEST set to get true performance
    print("\nEvaluating on TEST set with optimal threshold...")
    test_dataset = QualityInspectionDataset(
        root_dir=config['data']['data_path'],
        mode='test',
        transform=transform,
        use_only_good=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=32, 
        shuffle=False
    )
    
    test_errors = []
    test_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            reconstructions = autoencoder(images)
            error = torch.mean((reconstructions - images) ** 2, dim=[1, 2, 3])
            test_errors.extend(error.cpu().numpy())
            test_labels.extend(labels.numpy())
    
    test_errors = np.array(test_errors)
    test_labels = np.array(test_labels)
    
    # Calculate performance on test set
    test_predictions = (test_errors >= optimal_threshold).astype(int)
    test_accuracy = np.mean(test_predictions == test_labels)
    
    tp = np.sum((test_predictions == 1) & (test_labels == 1))
    fp = np.sum((test_predictions == 1) & (test_labels == 0))
    fn = np.sum((test_predictions == 0) & (test_labels == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nPerformance on TEST set with optimal threshold:")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1_score:.4f}")
    
    # Plot results
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Error distribution on validation set
    plt.subplot(1, 3, 1)
    good_errors = reconstruction_errors[true_labels == 0]
    defective_errors = reconstruction_errors[true_labels == 1]
    
    plt.hist(good_errors, alpha=0.7, bins=30, label='Good (Val)', color='green')
    plt.hist(defective_errors, alpha=0.7, bins=30, label='Defective (Val)', color='red')
    plt.axvline(x=optimal_threshold, color='black', linestyle='--', label=f'Optimal: {optimal_threshold:.4f}')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Frequency')
    plt.title('Validation Set: Error Distribution')
    plt.legend()
    
    # Plot 2: ROC curve on validation set
    plt.subplot(1, 3, 2)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Validation Set: ROC Curve')
    plt.legend(loc="lower right")
    
    # Plot 3: Error distribution on test set
    plt.subplot(1, 3, 3)
    test_good_errors = test_errors[test_labels == 0]
    test_defective_errors = test_errors[test_labels == 1]
    
    plt.hist(test_good_errors, alpha=0.7, bins=30, label='Good (Test)', color='lightgreen')
    plt.hist(test_defective_errors, alpha=0.7, bins=30, label='Defective (Test)', color='salmon')
    plt.axvline(x=optimal_threshold, color='black', linestyle='--', label=f'Threshold: {optimal_threshold:.4f}')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Frequency')
    plt.title('Test Set: Error Distribution')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('autoencoder_analysis_corrected.png')
    plt.show()
    
    # Ask for confirmation before updating config
    response = input("\nDo you want to update the config with this threshold? (y/n): ")
    if response.lower() == 'y':
        # Update config with optimal threshold
        config['autoencoder']['threshold'] = float(optimal_threshold)
        with open('config.yaml', 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"Updated config.yaml with optimal threshold: {optimal_threshold:.6f}")
        print("Please restart your application for changes to take effect.")
    else:
        print("Config not updated.")
    
    return optimal_threshold

if __name__ == '__main__':
    analyze_autoencoder_threshold_corrected()