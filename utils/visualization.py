import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
from PIL import Image
import io
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

def plot_training_history(history, model_type='supervised'):
    """
    Plot training history (loss and accuracy curves)
    
    Args:
        history (dict): Training history containing loss and accuracy values
        model_type (str): Type of model ('supervised' or 'autoencoder')
    """
    fig, axes = plt.subplots(1, 2 if model_type == 'supervised' else 1, figsize=(15, 5))
    
    if model_type == 'supervised':
        # Plot training and validation loss
        axes[0].plot(history['train_loss'], label='Training Loss')
        axes[0].plot(history['val_loss'], label='Validation Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot training and validation accuracy
        axes[1].plot(history['train_acc'], label='Training Accuracy')
        axes[1].plot(history['val_acc'], label='Validation Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
    
    else:  # Autoencoder
        # Plot training and validation loss
        axes.plot(history['train_loss'], label='Training Loss')
        axes.plot(history['val_loss'], label='Validation Loss')
        axes.set_title('Autoencoder Training and Validation Loss')
        axes.set_xlabel('Epoch')
        axes.set_ylabel('Reconstruction Loss (MSE)')
        axes.legend()
        axes.grid(True)
    
    plt.tight_layout()
    return fig

def plot_image_with_prediction(image_bytes, prediction_result):
    """
    Plot image with prediction results
    
    Args:
        image_bytes (bytes): Image data in bytes
        prediction_result (dict): Prediction results
    
    Returns:
        matplotlib.figure.Figure: Figure with image and prediction
    """
    # Convert bytes to PIL Image
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Display image
    ax.imshow(np.array(image))
    ax.axis('off')
    
    # Add prediction text
    prediction = prediction_result['prediction']
    model_type = prediction_result.get('model_type', 'Model')
    
    if prediction == 'Defective':
        color = 'red'
        confidence = prediction_result.get('confidence', prediction_result.get('anomaly_score', 0))
        text = f"Prediction: {prediction}\n{model_type}\n"
        if 'confidence' in prediction_result:
            text += f"Confidence: {confidence:.3f}"
        else:
            text += f"Anomaly Score: {confidence:.3f}"
    else:
        color = 'green'
        confidence = prediction_result.get('confidence', 1 - prediction_result.get('anomaly_score', 0))
        text = f"Prediction: {prediction}\n{model_type}\n"
        if 'confidence' in prediction_result:
            text += f"Confidence: {confidence:.3f}"
        else:
            text += f"Anomaly Score: {1 - confidence:.3f}"
    
    ax.set_title(text, color=color, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig

def visualize_defects(model, data_loader, device, num_images=5, model_type='supervised'):
    """
    Visualize defect detection results
    
    Args:
        model: Trained model
        data_loader: Data loader with images
        device: Device to run model on
        num_images (int): Number of images to visualize
        model_type (str): Type of model ('supervised' or 'autoencoder')
    
    Returns:
        matplotlib.figure.Figure: Figure with visualization
    """
    model.eval()
    images, labels, predictions = [], [], []
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            if batch_idx >= num_images:
                break
            
            data = data.to(device)
            output = model(data)
            
            if model_type == 'supervised':
                pred = output.argmax(dim=1, keepdim=True)
                predictions.extend(pred.cpu().numpy())
            else:
                # For autoencoder, calculate reconstruction error
                reconstruction_error = torch.nn.functional.mse_loss(output, data, reduction='none')
                reconstruction_error = reconstruction_error.mean(dim=[1, 2, 3])
                predictions.extend(reconstruction_error.cpu().numpy())
            
            images.extend(data.cpu())
            labels.extend(target.numpy())
    
    # Create visualization
    fig, axes = plt.subplots(2, num_images, figsize=(15, 6))
    if num_images == 1:
        axes = axes.reshape(2, 1)
    
    for i in range(num_images):
        # Display original image
        img = images[i].permute(1, 2, 0).numpy()
        img = np.clip(img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)
        
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {'Defective' if labels[i] == 1 else 'Good'}")
        axes[0, i].axis('off')
        
        # Display prediction
        if model_type == 'supervised':
            pred_label = 'Defective' if predictions[i] == 1 else 'Good'
            color = 'red' if predictions[i] != labels[i] else 'green'
            axes[1, i].set_title(f"Pred: {pred_label}", color=color)
        else:
            # For autoencoder, show reconstruction and error
            recon_img = model(images[i].unsqueeze(0).to(device))[0].cpu().permute(1, 2, 0).numpy()
            recon_img = np.clip(recon_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)
            
            axes[1, i].imshow(recon_img)
            axes[1, i].set_title(f"Error: {predictions[i]:.4f}")
        
        axes[1, i].axis('off')
    
    plt.tight_layout()
    return fig

def plot_confusion_matrix(true_labels, predictions, class_names):
    """
    Plot confusion matrix
    
    Args:
        true_labels (array): True labels
        predictions (array): Predicted labels
        class_names (list): List of class names
    
    Returns:
        matplotlib.figure.Figure: Confusion matrix plot
    """
    cm = confusion_matrix(true_labels, predictions)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    ax.set_title('Confusion Matrix')
    
    # Add classification report
    report = classification_report(true_labels, predictions, 
                                  target_names=class_names, output_dict=True)
    report_text = "\nClassification Report:\n"
    for cls in class_names:
        report_text += f"{cls}: Precision={report[cls]['precision']:.3f}, Recall={report[cls]['recall']:.3f}, F1={report[cls]['f1-score']:.3f}\n"
    
    report_text += f"\nAccuracy: {report['accuracy']:.3f}"
    
    plt.figtext(0.5, -0.2, report_text, ha="center", fontsize=10, 
                bbox={"facecolor":"orange", "alpha":0.2, "pad":5})
    
    plt.tight_layout()
    return fig

def plot_anomaly_scores(scores, labels, threshold=None):
    """
    Plot anomaly scores distribution
    
    Args:
        scores (array): Anomaly scores
        labels (array): True labels (0=normal, 1=anomaly)
        threshold (float): Anomaly threshold
    
    Returns:
        matplotlib.figure.Figure: Anomaly scores plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Convert to numpy arrays if they are tensors
    if torch.is_tensor(scores):
        scores = scores.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    
    # Plot distribution
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    
    ax1.hist(normal_scores, alpha=0.7, bins=30, label='Normal', color='green')
    ax1.hist(anomaly_scores, alpha=0.7, bins=30, label='Anomaly', color='red')
    
    if threshold is not None:
        ax1.axvline(x=threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.3f}')
    
    ax1.set_xlabel('Anomaly Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Anomaly Scores')
    ax1.legend()
    ax1.grid(True)
    
    # Plot ROC curve (simplified)
    thresholds = np.linspace(np.min(scores), np.max(scores), 100)
    tpr = []  # True Positive Rate
    fpr = []  # False Positive Rate
    
    for thresh in thresholds:
        predictions = (scores >= thresh).astype(int)
        tp = np.sum((predictions == 1) & (labels == 1))
        fp = np.sum((predictions == 1) & (labels == 0))
        tn = np.sum((predictions == 0) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))
        
        tpr.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
        fpr.append(fp / (fp + tn) if (fp + tn) > 0 else 0)
    
    ax2.plot(fpr, tpr, color='blue', lw=2)
    ax2.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.grid(True)
    
    plt.tight_layout()
    return fig

def save_training_plots(history, output_dir, model_type='supervised'):
    """
    Save training plots to file
    
    Args:
        history (dict): Training history
        output_dir (str): Output directory
        model_type (str): Type of model
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot training history
    fig = plot_training_history(history, model_type)
    fig.savefig(os.path.join(output_dir, f'{model_type}_training_history.png'), 
                bbox_inches='tight', dpi=300)
    plt.close(fig)
    
    print(f"Training plots saved to {output_dir}")