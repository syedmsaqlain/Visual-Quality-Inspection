# Visual Quality Inspection System

A deep learning-based visual quality inspection system that detects defects in products using both supervised and unsupervised learning approaches.

## Features

- **Dual Model Approach**: Uses both supervised CNN and unsupervised autoencoder models
- **Web Interface**: User-friendly Flask web application for easy interaction
- **Real-time Analysis**: Instant defect detection with confidence scores
- **Customizable**: Easy to adapt for different industries and defect types
- **Comprehensive Evaluation**: Detailed performance metrics and visualizations

## Model Architectures

### 1. Supervised CNN Model
- Convolutional Neural Network for classification
- Trained on labeled data (good vs defective)
- Outputs: Prediction + Confidence score

### 2. Unsupervised Autoencoder
- Learns normal patterns from good samples only
- Detects anomalies based on reconstruction error
- No need for labeled defective data during training

## Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd visual-quality-inspection