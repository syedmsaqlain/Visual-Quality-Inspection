import torch
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, data_loader, device, model_type='supervised'):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        data_loader: Data loader for evaluation
        device: Device to run evaluation on
        model_type (str): Type of model ('supervised' or 'autoencoder')
    
    Returns:
        dict: Evaluation metrics
    """
    model.eval()
    all_labels = []
    all_predictions = []
    all_scores = []
    
    with torch.no_grad():
        for data, labels in data_loader:
            data = data.to(device)
            labels = labels.to(device)
            
            if model_type == 'supervised':
                outputs = model(data)
                _, preds = torch.max(outputs, 1)
                scores = torch.softmax(outputs, dim=1)[:, 1]  # Probability of defective class
                
                all_predictions.extend(preds.cpu().numpy())
                all_scores.extend(scores.cpu().numpy())
            
            else:  # Autoencoder
                reconstructions = model(data)
                # Calculate reconstruction error as anomaly score
                errors = torch.mean((reconstructions - data) ** 2, dim=[1, 2, 3])
                # Convert to binary predictions using a threshold (you might want to tune this)
                preds = (errors > 0.02).long()  # Example threshold
                
                all_predictions.extend(preds.cpu().numpy())
                all_scores.extend(errors.cpu().numpy())
            
            all_labels.extend(labels.cpu().numpy())
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_scores = np.array(all_scores)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(all_labels, all_predictions),
        'precision': precision_score(all_labels, all_predictions, zero_division=0),
        'recall': recall_score(all_labels, all_predictions, zero_division=0),
        'f1_score': f1_score(all_labels, all_predictions, zero_division=0),
        'confusion_matrix': confusion_matrix(all_labels, all_predictions)
    }
    
    # For supervised models, calculate AUC
    if model_type == 'supervised' and len(np.unique(all_labels)) > 1:
        try:
            metrics['auc'] = roc_auc_score(all_labels, all_scores)
        except:
            metrics['auc'] = 0.0
    
    return metrics

def print_evaluation_metrics(metrics, model_type='supervised'):
    """
    Print evaluation metrics in a formatted way
    
    Args:
        metrics (dict): Evaluation metrics
        model_type (str): Type of model
    """
    print(f"\n{'='*50}")
    print(f"{model_type.upper()} MODEL EVALUATION")
    print(f"{'='*50}")
    
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    
    if 'auc' in metrics:
        print(f"AUC:       {metrics['auc']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(metrics['confusion_matrix'])

def plot_metrics_comparison(metrics_supervised, metrics_autoencoder):
    """
    Plot comparison between supervised and autoencoder models
    
    Args:
        metrics_supervised (dict): Supervised model metrics
        metrics_autoencoder (dict): Autoencoder metrics
    
    Returns:
        matplotlib.figure.Figure: Comparison plot
    """
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    supervised_values = [
        metrics_supervised['accuracy'],
        metrics_supervised['precision'],
        metrics_supervised['recall'],
        metrics_supervised['f1_score']
    ]
    
    autoencoder_values = [
        metrics_autoencoder['accuracy'],
        metrics_autoencoder['precision'],
        metrics_autoencoder['recall'],
        metrics_autoencoder['f1_score']
    ]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, supervised_values, width, label='Supervised')
    bars2 = ax.bar(x + width/2, autoencoder_values, width, label='Autoencoder')
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')
    
    plt.tight_layout()
    return fig