import os
import io
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from inference import predict_supervised, predict_autoencoder
from utils.visualization import plot_image_with_prediction

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    # Read image file
    img_bytes = file.read()
    
    # Get model type from request
    model_type = request.form.get('model_type', 'supervised')
    
    # Make prediction
    if model_type == 'supervised':
        prediction, confidence = predict_supervised(img_bytes)
        result = {
            'prediction': 'Defective' if prediction == 1 else 'Good',
            'confidence': float(confidence),
            'model_type': 'Supervised CNN'
        }
    else:
        anomaly_score, is_defective = predict_autoencoder(img_bytes)
        result = {
            'prediction': 'Defective' if is_defective else 'Good',
            'anomaly_score': float(anomaly_score),
            'model_type': 'Unsupervised Autoencoder'
        }
    
    # Create visualization
    fig = plot_image_with_prediction(img_bytes, result)
    
    # Convert plot to PNG image
    output = io.BytesIO()
    FigureCanvas(fig).print_png(output)
    plot_url = base64.b64encode(output.getvalue()).decode('utf-8')
    
    return jsonify({
        'result': result,
        'plot_url': f'data:image/png;base64,{plot_url}'
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)