document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const fileInput = document.getElementById('file-input');
    const fileInputLabel = fileInput.nextElementSibling;
    const analyzeBtn = document.getElementById('analyze-btn');
    const uploadForm = document.getElementById('upload-form');
    const resultsSection = document.getElementById('results');
    const loadingSection = document.getElementById('loading');
    const resultImage = document.getElementById('result-image');
    const predictionValue = document.getElementById('prediction-value');
    const confidenceValue = document.getElementById('confidence-value');
    const modelTypeValue = document.getElementById('model-type-value');
    const confidenceText = document.getElementById('confidence-text');

    // File input change handler
    fileInput.addEventListener('change', function(e) {
        if (this.files && this.files[0]) {
            const fileName = this.files[0].name;
            fileInputLabel.textContent = fileName;
            
            // Create and display image preview
            const reader = new FileReader();
            reader.onload = function(e) {
                resultImage.src = e.target.result;
            }
            reader.readAsDataURL(this.files[0]);
        }
    });

    // Form submission handler
    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const file = fileInput.files[0];
        if (!file) {
            showToast('Please select an image first', 'error');
            return;
        }

        const modelType = document.querySelector('input[name="model_type"]:checked').value;
        
        // Show loading, hide results
        loadingSection.style.display = 'block';
        resultsSection.style.display = 'none';
        analyzeBtn.disabled = true;

        try {
            const formData = new FormData();
            formData.append('file', file);
            formData.append('model_type', modelType);

            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Server error: ' + response.status);
            }

            const data = await response.json();

            if (data.error) {
                throw new Error(data.error);
            }

            // Update results
            updateResults(data.result, data.plot_url);
            showToast('Analysis completed successfully!', 'success');

        } catch (error) {
            console.error('Error:', error);
            showToast('Error: ' + error.message, 'error');
        } finally {
            loadingSection.style.display = 'none';
            resultsSection.style.display = 'block';
            analyzeBtn.disabled = false;
        }
    });

    function updateResults(result, plotUrl) {
        // Update prediction text
        predictionValue.textContent = result.prediction;
        predictionValue.className = result.prediction.toLowerCase() === 'defective' ? 
            'prediction-defective' : 'prediction-good';
        
        // Update confidence/score
        if (result.confidence !== undefined) {
            confidenceText.textContent = 'Confidence: ';
            confidenceValue.textContent = (result.confidence * 100).toFixed(1) + '%';
        } else {
            confidenceText.textContent = 'Anomaly Score: ';
            confidenceValue.textContent = result.anomaly_score.toFixed(4);
        }
        
        // Update model type
        modelTypeValue.textContent = result.model_type;
        
        // Update plot image
        resultImage.src = plotUrl;
        
        // Show results section
        resultsSection.style.display = 'block';
    }

    function showToast(message, type = 'info') {
        // Remove existing toasts
        const existingToasts = document.querySelectorAll('.toast');
        existingToasts.forEach(toast => toast.remove());

        // Create new toast
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;
        document.body.appendChild(toast);

        // Show toast
        setTimeout(() => toast.classList.add('show'), 100);

        // Hide toast after 3 seconds
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    // Drag and drop functionality
    const dropArea = document.querySelector('.upload-section');
    
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, unhighlight, false);
    });

    function highlight() {
        dropArea.style.backgroundColor = '#f0f0f0';
    }

    function unhighlight() {
        dropArea.style.backgroundColor = 'white';
    }

    dropArea.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        
        if (files.length > 0) {
            fileInput.files = files;
            
            // Trigger change event
            const event = new Event('change');
            fileInput.dispatchEvent(event);
        }
    }

    // Add some sample images for demonstration
    addSampleImages();

    function addSampleImages() {
        const sampleImages = [
            {name: 'Sample Good', url: '/static/good.png'},
            {name: 'Sample Defective', url: '/static/defective.png'}
        ];

        const samplesContainer = document.createElement('div');
        samplesContainer.className = 'sample-images';
        samplesContainer.style.marginTop = '20px';
        samplesContainer.style.textAlign = 'center';

        samplesContainer.innerHTML = `
            <h3 style="margin-bottom: 15px; color: black;">Try Sample Images</h3>
            <div style="display: flex; gap: 15px; justify-content: center;">
                ${sampleImages.map(img => `
                    <div style="cursor: pointer; border: 2px solid white; border-radius: 8px; padding: 5px;">
                        <img src="${img.url}" alt="${img.name}" style="width: 100px; height: 100px; border-radius: 5px;">
                        <div style="color: black; margin-top: 5px; font-size: 12px;">${img.name}</div>
                    </div>
                `).join('')}
            </div>
        `;

        uploadForm.appendChild(samplesContainer);

        // Add click handlers for sample images
        samplesContainer.querySelectorAll('img').forEach((img, index) => {
            img.addEventListener('click', async () => {
                // Fetch the sample image
                const response = await fetch(img.src);
                const blob = await response.blob();
                const file = new File([blob], `sample-${index}.png`, {type: 'image/png'});
                
                // Create a data transfer object to simulate file input
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(file);
                fileInput.files = dataTransfer.files;
                
                // Trigger change event
                const event = new Event('change');
                fileInput.dispatchEvent(event);
                
                showToast(`Loaded ${sampleImages[index].name}`, 'success');
            });
        });
    }
});