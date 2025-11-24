"""
Fake News Detection - Flask Backend
====================================
This is the web server that serves predictions from the trained model.
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import re

app = Flask(__name__)
CORS(app)

# ==========================================
# LOAD MODEL AND VECTORIZER
# ==========================================
print("Loading model and vectorizer...")
try:
    model = joblib.load('fake_news_model2.pkl')
    vectorizer = joblib.load('vectorizer2.pkl')
    print("✓ Model and vectorizer loaded successfully!")
    print(f"✓ Model classes: {model.classes_}")  # Should show [0, 1]
except FileNotFoundError:
    print("ERROR: Model files not found!")
    print("Please run the training script first to generate the model files.")
    exit()

# ==========================================
# TEXT PREPROCESSING FUNCTION
# ==========================================
def preprocess_text(text):
    """
    Clean and preprocess text - MUST match training preprocessing!
    This is crucial for accurate predictions.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ==========================================
# ROUTES
# ==========================================

@app.route('/')
def home():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint
    Receives news text and returns prediction
    """
    try:
        # Get the text from request
        data = request.get_json()
        text = data.get('text', '')
        
        # Validate input
        if not text or len(text.strip()) == 0:
            return jsonify({
                'error': 'Please enter some text to analyze'
            }), 400
        
        # Preprocess the text (same as training!)
        cleaned_text = preprocess_text(text)
        
        # Vectorize the text
        text_vectorized = vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = model.predict(text_vectorized)[0]
        probabilities = model.predict_proba(text_vectorized)[0]
        
        # Interpret results
        # prediction = 1 means Real News
        # prediction = 0 means Fake News
        if prediction == 0:
            result = "Fake News"
            confidence = round(probabilities[0] * 100, 2)
        else:
            result = "Real News"
            confidence = round(probabilities[1] * 100, 2)
        
        return jsonify({
            'prediction': result,
            'confidence': f"{confidence}%",
            'raw_prediction': int(prediction),
            'probabilities': {
                'fake': round(probabilities[0] * 100, 2),
                'real': round(probabilities[1] * 100, 2)
            }
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/debug', methods=['GET'])
def debug():
    """
    Debug endpoint to check model configuration
    Access: http://localhost:5000/debug?text=sample news text
    """
    try:
        sample_text = request.args.get('text', 'This is a test news article')
        
        # Preprocess
        cleaned = preprocess_text(sample_text)
        
        # Vectorize
        vectorized = vectorizer.transform([cleaned])
        
        # Predict
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        
        return jsonify({
            'model_classes': list(model.classes_),
            'sample_text': sample_text,
            'cleaned_text': cleaned,
            'prediction': int(prediction),
            'probabilities': {
                'class_0_fake': float(probabilities[0]),
                'class_1_real': float(probabilities[1])
            },
            'result': 'Real News' if prediction == 1 else 'Fake News',
            'vector_shape': vectorized.shape,
            'non_zero_features': int(vectorized.nnz)
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None
    })

# ==========================================
# RUN THE APP
# ==========================================
if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting Fake News Detection Server")
    print("="*50)
    print("Access the app at: http://localhost:5000")
    print("Debug endpoint: http://localhost:5000/debug?text=your+text+here")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)