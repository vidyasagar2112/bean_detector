import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import base64
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, render_template
import os
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
CLASS_NAMES = ['angular_leaf_spot', 'bean_rust', 'healthy']
IMG_SIZE = (299, 299)
MODEL_PATH = 'models/SUPERIOR_bean_model.h5'

# Global model variable
model = None
model_loaded = False

def load_tf_2_19_model():
    """Load TensorFlow 2.19.0 model with compatibility handling"""
    global model, model_loaded
    
    print("🚀 LOADING TENSORFLOW 2.19.0 MODEL...")
    print(f"🔧 TF Version: {tf.__version__}")
    print(f"📁 Model: {MODEL_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found: {MODEL_PATH}")
        return False
    
    try:
        # Try multiple loading strategies
        strategies = [
            ("Direct load", lambda: keras.models.load_model(MODEL_PATH)),
            ("Load without compilation", lambda: keras.models.load_model(MODEL_PATH, compile=False)),
            ("Load with safe_mode=False", lambda: keras.models.load_model(MODEL_PATH, safe_mode=False)),
        ]
        
        for strategy_name, strategy_func in strategies:
            print(f"🔄 Trying: {strategy_name}")
            try:
                model = strategy_func()
                print(f"✅ SUCCESS with {strategy_name}!")
                
                # Test model
                dummy_input = np.random.random((1, 299, 299, 3)).astype(np.float32)
                predictions = model.predict(dummy_input, verbose=0)
                print(f"🧪 Model test passed! Output: {predictions.shape}")
                
                model_loaded = True
                return True
                
            except Exception as e:
                print(f"❌ Failed with {strategy_name}: {e}")
                continue
        
        return False
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def initialize_model():
    """Initialize the model"""
    global model, model_loaded
    
    print("=" * 60)
    print("🌱 BEAN DISEASE DETECTOR - TENSORFLOW 2.19.0")
    print("=" * 60)
    
    if os.path.exists(MODEL_PATH):
        file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"📁 Model found: {MODEL_PATH} ({file_size:.1f} MB)")
        
        if load_tf_2_19_model():
            print("🎉 TENSORFLOW 2.19.0 MODEL LOADED SUCCESSFULLY!")
            print(f"📐 Input shape: {model.input_shape}")
            print(f"📊 Output shape: {model.output_shape}")
        else:
            print("❌ FAILED TO LOAD MODEL!")
            model_loaded = False
    else:
        print(f"❌ Model file not found: {MODEL_PATH}")
        model_loaded = False

# Initialize model
initialize_model()

def preprocess_image_exact(image):
    """EXACT preprocessing as used during training"""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to exact training size
        image = image.resize(IMG_SIZE)
        
        # Convert to array
        img_array = np.array(image)
        
        # EXACT preprocessing: rescale to [0,1] as in training
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
        
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        raise

def create_prediction_plot(predictions, class_names):
    """Create prediction probabilities plot"""
    try:
        plt.figure(figsize=(10, 6))
        colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']
        bars = plt.bar(range(len(predictions)), predictions, color=colors)
        
        plt.title('Disease Prediction Probabilities', fontsize=16, fontweight='bold')
        plt.xlabel('Disease Types', fontsize=12)
        plt.ylabel('Probability', fontsize=12)
        plt.xticks(range(len(predictions)), class_names, rotation=45)
        plt.ylim(0, 1)
        
        for i, (bar, val) in enumerate(zip(bars, predictions)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        
        return plot_data
    except Exception as e:
        logger.error(f"Error creating plot: {e}")
        return ""

def get_disease_info(disease):
    """Get information about the detected disease"""
    info = {
        'angular_leaf_spot': {
            'name': 'Angular Leaf Spot',
            'description': 'Caused by the fungus Phaeoisariopsis griseola, this disease causes angular spots on leaves.',
            'symptoms': 'Angular, water-soaked spots that turn brown or black',
            'treatment': 'Use fungicides like chlorothalonil or copper-based products. Remove infected plants.'
        },
        'bean_rust': {
            'name': 'Bean Rust',
            'description': 'Caused by the fungus Uromyces appendiculatus, characterized by rust-colored pustules.',
            'symptoms': 'Small, rust-colored pustules on leaves and stems',
            'treatment': 'Apply fungicides like tebuconazole or azoxystrobin. Ensure good air circulation.'
        },
        'healthy': {
            'name': 'Healthy Bean Plant',
            'description': 'The plant shows no signs of disease and is growing normally.',
            'symptoms': 'No visible symptoms of disease. Leaves are green and vibrant.',
            'treatment': 'Continue good agricultural practices. Monitor regularly.'
        }
    }
    return info.get(disease, {})

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            return jsonify({'success': False, 'error': 'Please upload an image file (PNG, JPG, JPEG)'})
        
        # Check file size (max 10MB)
        file.seek(0, 2)
        file_size = file.tell()
        file.seek(0)
        if file_size > 10 * 1024 * 1024:
            return jsonify({'success': False, 'error': 'File size too large. Please upload image smaller than 10MB.'})
        
        # Process image with EXACT training preprocessing
        image = Image.open(file.stream)
        original_image = image.copy()
        processed_image = preprocess_image_exact(image)
        
        # Predict
        if model is not None and model_loaded:
            try:
                predictions = model.predict(processed_image, verbose=0)[0]
                predicted_idx = np.argmax(predictions)
                prediction = CLASS_NAMES[predicted_idx]
                confidence = float(predictions[predicted_idx])
                
                plot_data = create_prediction_plot(predictions, CLASS_NAMES)
                model_status = 'tf_2_19_model_loaded'
                
            except Exception as e:
                logger.error(f"Model prediction failed: {e}")
                return jsonify({
                    'success': False, 
                    'error': f'Model prediction error: {str(e)}'
                })
        else:
            return jsonify({
                'success': False, 
                'error': 'Model not loaded'
            })
        
        # Convert image for display
        buffered = io.BytesIO()
        original_image.resize((300, 300)).save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        disease_info = get_disease_info(prediction)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': confidence,
            'confidence_percentage': f"{confidence*100:.1f}%",
            'image': img_str,
            'plot': plot_data,
            'disease_info': disease_info,
            'all_predictions': {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))},
            'model_status': model_status
        })
            
    except Exception as e:
        return jsonify({'success': False, 'error': f'Prediction failed: {str(e)}'})

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy' if model_loaded else 'error',
        'model_loaded': model_loaded,
        'model_file_exists': os.path.exists(MODEL_PATH),
        'model_status': 'tf_2_19_loaded' if model_loaded else 'failed',
        'tensorflow_version': tf.__version__,
        'required_version': '2.19.0'
    })

if __name__ == '__main__':
    print("🌱 BEAN DISEASE DETECTOR STARTED")
    print("=" * 50)
    print(f"🔧 TensorFlow: {tf.__version__}")
    print(f"✅ Model status: {'LOADED' if model_loaded else 'FAILED'}")
    print(f"📍 Web interface: http://localhost:5000")
    print(f"🔍 Health check: http://localhost:5000/health")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)