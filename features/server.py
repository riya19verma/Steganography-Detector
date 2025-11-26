"""
Flask Server for Steganalysis Detection
Provides REST API for image analysis
"""

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import cv2
import numpy as np
import pickle
import base64
import io
from PIL import Image
import os
from werkzeug.utils import secure_filename

# Import the detector class (assuming it's in the same directory)
# You'll need to have your detector code available
from detector import SteganalysisDetector

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_PATH = 'stego_detector_model.pkl'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Load the trained model
print("Loading model...")
detector = SteganalysisDetector()
try:
    detector.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"⚠️  Warning: Could not load model - {e}")
    print("Server will start but predictions will fail until model is loaded.")

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def decode_base64_image(base64_string):
    """Decode base64 string to numpy array."""
    try:
        # Remove data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        # Decode base64
        img_data = base64.b64decode(base64_string)
        
        # Convert to numpy array
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return img
    except Exception as e:
        raise ValueError(f"Failed to decode image: {str(e)}")

# ============ API ENDPOINTS ============

@app.route('/')
def home():
    """Serve the web interface."""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Steganalysis Detector</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            .container {
                max-width: 800px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                padding: 40px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            }
            h1 {
                color: #667eea;
                text-align: center;
                margin-bottom: 10px;
                font-size: 2.5em;
            }
            .subtitle {
                text-align: center;
                color: #666;
                margin-bottom: 40px;
            }
            .upload-area {
                border: 3px dashed #667eea;
                border-radius: 15px;
                padding: 60px 20px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s;
                margin-bottom: 30px;
            }
            .upload-area:hover {
                border-color: #764ba2;
                background: #f8f9ff;
            }
            .upload-area.dragover {
                background: #e8ebff;
                border-color: #764ba2;
            }
            #fileInput {
                display: none;
            }
            .upload-icon {
                font-size: 4em;
                margin-bottom: 20px;
            }
            button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 15px 40px;
                border-radius: 10px;
                font-size: 1.1em;
                cursor: pointer;
                transition: transform 0.2s;
                width: 100%;
                font-weight: bold;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
            }
            button:disabled {
                background: #ccc;
                cursor: not-allowed;
            }
            .preview-container {
                margin: 30px 0;
                text-align: center;
            }
            .preview-image {
                max-width: 100%;
                max-height: 400px;
                border-radius: 10px;
                box-shadow: 0 5px 20px rgba(0,0,0,0.2);
            }
            .result {
                margin-top: 30px;
                padding: 30px;
                border-radius: 15px;
                text-align: center;
                display: none;
            }
            .result.cover {
                background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
            }
            .result.stego {
                background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            }
            .result-title {
                font-size: 2em;
                font-weight: bold;
                margin-bottom: 15px;
                color: white;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            }
            .confidence {
                font-size: 1.5em;
                color: white;
                margin-bottom: 10px;
            }
            .progress-bar {
                width: 100%;
                height: 30px;
                background: rgba(255,255,255,0.3);
                border-radius: 15px;
                overflow: hidden;
                margin-top: 15px;
            }
            .progress-fill {
                height: 100%;
                background: white;
                transition: width 0.5s;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: bold;
                color: #667eea;
            }
            .loading {
                display: none;
                text-align: center;
                margin: 20px 0;
            }
            .spinner {
                border: 4px solid #f3f3f3;
                border-top: 4px solid #667eea;
                border-radius: 50%;
                width: 50px;
                height: 50px;
                animation: spin 1s linear infinite;
                margin: 0 auto;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .stats {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 15px;
                margin-top: 20px;
            }
            .stat-box {
                background: rgba(255,255,255,0.3);
                padding: 15px;
                border-radius: 10px;
                color: white;
            }
            .stat-label {
                font-size: 0.9em;
                opacity: 0.9;
            }
            .stat-value {
                font-size: 1.5em;
                font-weight: bold;
                margin-top: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔍 Steganalysis Detector</h1>
            <p class="subtitle">Detect hidden data in images using AI</p>
            
            <div class="upload-area" id="uploadArea">
                <div class="upload-icon">📁</div>
                <h3>Drop image here or click to upload</h3>
                <p style="color: #999; margin-top: 10px;">Supports PNG, JPG, BMP (Max 16MB)</p>
                <input type="file" id="fileInput" accept="image/*">
            </div>
            
            <div class="preview-container" id="previewContainer" style="display: none;">
                <img id="previewImage" class="preview-image">
            </div>
            
            <button id="analyzeBtn" disabled>Analyze Image</button>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p style="margin-top: 15px; color: #667eea;">Analyzing image...</p>
            </div>
            
            <div class="result" id="result">
                <div class="result-title" id="resultTitle"></div>
                <div class="confidence" id="confidenceText"></div>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                <div class="stats">
                    <div class="stat-box">
                        <div class="stat-label">Prediction</div>
                        <div class="stat-value" id="predictionStat"></div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-label">Confidence</div>
                        <div class="stat-value" id="confidenceStat"></div>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            const uploadArea = document.getElementById('uploadArea');
            const fileInput = document.getElementById('fileInput');
            const previewContainer = document.getElementById('previewContainer');
            const previewImage = document.getElementById('previewImage');
            const analyzeBtn = document.getElementById('analyzeBtn');
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            
            let selectedFile = null;
            
            // Click to upload
            uploadArea.addEventListener('click', () => fileInput.click());
            
            // Drag and drop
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
                    handleFile(files[0]);
                }
            });
            
            fileInput.addEventListener('change', (e) => {
                if (e.target.files.length > 0) {
                    handleFile(e.target.files[0]);
                }
            });
            
            function handleFile(file) {
                if (!file.type.match('image.*')) {
                    alert('Please select an image file');
                    return;
                }
                
                selectedFile = file;
                
                // Show preview
                const reader = new FileReader();
                reader.onload = (e) => {
                    previewImage.src = e.target.result;
                    previewContainer.style.display = 'block';
                    analyzeBtn.disabled = false;
                    result.style.display = 'none';
                };
                reader.readAsDataURL(file);
            }
            
            analyzeBtn.addEventListener('click', async () => {
                if (!selectedFile) return;
                
                // Show loading
                loading.style.display = 'block';
                result.style.display = 'none';
                analyzeBtn.disabled = true;
                
                // Create form data
                const formData = new FormData();
                formData.append('image', selectedFile);
                
                try {
                    const response = await fetch('/api/analyze', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        showResult(data);
                    } else {
                        alert('Error: ' + data.error);
                    }
                } catch (error) {
                    alert('Failed to analyze image: ' + error.message);
                } finally {
                    loading.style.display = 'none';
                    analyzeBtn.disabled = false;
                }
            });
            
            function showResult(data) {
                const prediction = data.prediction;
                const confidence = data.confidence * 100;
                
                // Set result class and content
                result.className = 'result ' + prediction.toLowerCase();
                result.style.display = 'block';
                
                // Set title
                if (prediction === 'Cover') {
                    document.getElementById('resultTitle').textContent = '✅ Clean Image';
                } else {
                    document.getElementById('resultTitle').textContent = '⚠️ Steganography Detected!';
                }
                
                // Set confidence
                document.getElementById('confidenceText').textContent = 
                    `Confidence: ${confidence.toFixed(2)}%`;
                
                // Animate progress bar
                const progressFill = document.getElementById('progressFill');
                setTimeout(() => {
                    progressFill.style.width = confidence + '%';
                    progressFill.textContent = confidence.toFixed(1) + '%';
                }, 100);
                
                // Set stats
                document.getElementById('predictionStat').textContent = prediction;
                document.getElementById('confidenceStat').textContent = confidence.toFixed(2) + '%';
                
                // Scroll to result
                result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
        </script>
    </body>
    </html>
    """
    return render_template_string(html)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model is not None
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_image():
    """
    Analyze uploaded image for steganography.
    Accepts: multipart/form-data with 'image' field
    Returns: JSON with prediction and confidence
    """
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, BMP'
            }), 400
        
        # Read image
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({
                'success': False,
                'error': 'Failed to decode image'
            }), 400
        
        # Save temporarily (optional)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        cv2.imwrite(filepath, img)
        
        # Perform prediction
        prediction, confidence = detector.predict(filepath)
        
        # Clean up
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': float(confidence),
            'image_shape': img.shape,
            'filename': filename
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analyze_base64', methods=['POST'])
def analyze_base64():
    """
    Analyze base64-encoded image.
    Accepts: JSON with 'image' field containing base64 string
    Returns: JSON with prediction and confidence
    """
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image data provided'
            }), 400
        
        # Decode base64 image
        img = decode_base64_image(data['image'])
        
        if img is None:
            return jsonify({
                'success': False,
                'error': 'Failed to decode image'
            }), 400
        
        # Save temporarily
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_base64.png')
        cv2.imwrite(temp_path, img)
        
        # Perform prediction
        prediction, confidence = detector.predict(temp_path)
        
        # Clean up
        os.remove(temp_path)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': float(confidence),
            'image_shape': img.shape
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/batch_analyze', methods=['POST'])
def batch_analyze():
    """
    Analyze multiple images at once.
    Accepts: multipart/form-data with multiple 'images[]' fields
    Returns: JSON with array of results
    """
    try:
        files = request.files.getlist('images[]')
        
        if not files:
            return jsonify({
                'success': False,
                'error': 'No images provided'
            }), 400
        
        results = []
        
        for file in files:
            if file and allowed_file(file.filename):
                # Read image
                img_bytes = file.read()
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if img is not None:
                    # Save temporarily
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    cv2.imwrite(filepath, img)
                    
                    # Predict
                    prediction, confidence = detector.predict(filepath)
                    
                    # Clean up
                    os.remove(filepath)
                    
                    results.append({
                        'filename': filename,
                        'prediction': prediction,
                        'confidence': float(confidence)
                    })
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(results)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting Steganalysis Server")
    print("="*60)
    print(f"Server running at: http://localhost:5000")
    print(f"API Endpoints:")
    print(f"  - POST /api/analyze          (Upload image)")
    print(f"  - POST /api/analyze_base64   (Base64 image)")
    print(f"  - POST /api/batch_analyze    (Multiple images)")
    print(f"  - GET  /api/health           (Health check)")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)