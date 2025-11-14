// Drag and drop functionality
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const predictBtn = document.getElementById('predictBtn');
const previewImage = document.getElementById('previewImage');
const resultSection = document.getElementById('resultSection');
const loading = document.getElementById('loading');
const errorDiv = document.getElementById('error');

// Drag and drop events
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

// File input change
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

function handleFileSelect(file) {
    if (!file.type.match('image.*')) {
        showError('Please select an image file (JPEG, PNG, etc.)');
        return;
    }
    
    // Display file info
    fileName.textContent = file.name;
    fileInfo.style.display = 'flex';
    
    // Enable predict button
    predictBtn.disabled = false;
    
    // Preview image
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function clearFile() {
    fileInput.value = '';
    fileInfo.style.display = 'none';
    predictBtn.disabled = true;
    resultSection.style.display = 'none';
    errorDiv.style.display = 'none';
}

function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
    loading.style.display = 'none';
}

function hideError() {
    errorDiv.style.display = 'none';
}

async function predict() {
    const file = fileInput.files[0];
    if (!file) return;
    
    hideError();
    loading.style.display = 'block';
    resultSection.style.display = 'none';
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
        } else {
            showError(result.error || 'Prediction failed');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        loading.style.display = 'none';
    }
}

function displayResults(result) {
    // Update prediction badge
    const predictionBadge = document.getElementById('predictionBadge');
    predictionBadge.textContent = result.disease_info.name;
    predictionBadge.className = 'prediction-badge ' + (result.prediction === 'healthy' ? 'healthy' : 'disease');
    
    // Update confidence
    document.getElementById('confidenceText').textContent = 
        `Confidence: ${result.confidence_percentage}`;
    
    // Update disease info
    const diseaseDetails = document.getElementById('diseaseDetails');
    diseaseDetails.innerHTML = `
        <div class="disease-detail">
            <strong>Description:</strong> ${result.disease_info.description}
        </div>
        <div class="disease-detail">
            <strong>Symptoms:</strong> ${result.disease_info.symptoms}
        </div>
        <div class="disease-detail">
            <strong>Treatment:</strong> ${result.disease_info.treatment}
        </div>
    `;
    
    // Update plot
    document.getElementById('predictionPlot').src = `data:image/png;base64,${result.plot}`;
    
    // Show results
    resultSection.style.display = 'block';
}

// Health check on page load
window.addEventListener('load', async () => {
    try {
        const response = await fetch('/health');
        const health = await response.json();
        console.log('System health:', health);
    } catch (error) {
        console.warn('Health check failed:', error);
    }
});