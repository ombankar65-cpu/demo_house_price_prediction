import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Load the trained linear regression model
MODEL_PATH = 'linear_model.pkl'

model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

# Define feature configuration
FEATURES = [
    {"name": "number of bedrooms", "label": "Bedrooms", "type": "number", "default": 3, "group": "Property Basics"},
    {"name": "number of bathrooms", "label": "Bathrooms", "type": "number", "default": 2, "group": "Property Basics"},
    {"name": "living area", "label": "Living Area (sq ft)", "type": "number", "default": 2000, "group": "Dimensions"},
    {"name": "lot area", "label": "Lot Area (sq ft)", "type": "number", "default": 5000, "group": "Dimensions"},
    {"name": "number of floors", "label": "Floors", "type": "number", "default": 1, "group": "Property Basics"},
    {"name": "waterfront present", "label": "Waterfront Present (0/1)", "type": "number", "default": 0, "group": "Features & Condition"},
    {"name": "number of views", "label": "Number of Views", "type": "number", "default": 0, "group": "Features & Condition"},
    {"name": "condition of the house", "label": "House Condition (1-5)", "type": "number", "default": 3, "group": "Features & Condition"},
    {"name": "grade of the house", "label": "House Grade (1-13)", "type": "number", "default": 7, "group": "Features & Condition"},
    {"name": "Area of the house(excluding basement)", "label": "Area Above Basement (sq ft)", "type": "number", "default": 1500, "group": "Dimensions"},
    {"name": "Area of the basement", "label": "Basement Area (sq ft)", "type": "number", "default": 500, "group": "Dimensions"},
    {"name": "Built Year", "label": "Built Year", "type": "number", "default": 1995, "group": "History"},
    {"name": "Renovation Year", "label": "Renovation Year (0 if none)", "type": "number", "default": 0, "group": "History"},
    {"name": "lot_area_renov", "label": "Renovated Lot Area", "type": "number", "default": 5000, "group": "Dimensions"},
    {"name": "Number of schools nearby", "label": "Schools Nearby", "type": "number", "default": 2, "group": "Location"},
    {"name": "Distance from the airport", "label": "Airport Distance (km/mi)", "type": "number", "default": 15, "group": "Location"}
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>House Price Predictor</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; }
    </style>
</head>
<body class="bg-slate-900 text-slate-100 min-h-screen py-10 px-4 sm:px-6 lg:px-8">
    <div class="max-w-4xl mx-auto">
        <!-- Header -->
        <div class="text-center mb-10">
            <h1 class="text-4xl font-extrabold tracking-tight text-white sm:text-5xl">
                Real Estate Valuation
            </h1>
            <p class="mt-3 text-lg text-slate-400">
                Enter the property specifications below to estimate its value using our linear model.
            </p>
        </div>

        <!-- Main Card -->
        <div class="bg-slate-800 rounded-2xl shadow-2xl border border-slate-700 p-6 sm:p-10">
            <form id="predict-form" class="space-y-8">
                
                <!-- Input Grid -->
                <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {% for feature in features %}
                    <div class="space-y-2">
                        <label for="{{ feature.name }}" class="block text-sm font-medium text-slate-300">
                            {{ feature.label }}
                        </label>
                        <input type="number" step="any" id="{{ feature.name }}" name="{{ feature.name }}" 
                               value="{{ feature.default }}" required
                               class="w-full px-4 py-2.5 bg-slate-900 border border-slate-700 rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                    </div>
                    {% endfor %}
                </div>

                <!-- Action Button -->
                <div class="pt-4">
                    <button type="submit" 
                            class="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-semibold py-3.5 px-6 rounded-lg shadow-lg hover:shadow-indigo-500/30 focus:outline-none focus:ring-2 focus:ring-indigo-500 transition duration-200">
                        Calculate Estimated Price
                    </button>
                </div>
            </form>

            <!-- Result Display -->
            <div id="result-box" class="hidden mt-8 p-6 bg-slate-900/80 rounded-xl border border-indigo-500/30 text-center">
                <span class="text-sm font-medium text-indigo-400 uppercase tracking-wider">Estimated Valuation</span>
                <div id="prediction-value" class="text-4xl font-bold text-white mt-1">--</div>
            </div>
        </div>
    </div>

    <script>
        document.getElementById('predict-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                
                const resultBox = document.getElementById('result-box');
                const predictionValue = document.getElementById('prediction-value');
                
                if (data.status === 'success') {
                    // Format prediction as currency
                    const formattedPrice = new Intl.NumberFormat('en-US', {
                        style: 'currency',
                        currency: 'USD',
                        maximumFractionDigits: 0
                    }).format(data.prediction);
                    
                    predictionValue.textContent = formattedPrice;
                    resultBox.classList.remove('hidden');
                } else {
                    alert('Error: ' + data.message);
                }
            } catch (err) {
                alert('An error occurred while generating prediction.');
            }
        });
    </script>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def index():
    return render_template_string(HTML_TEMPLATE, features=FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'status': 'error', 'message': 'Model file not found on server.'}), 500

    try:
        # Extract features in the precise order expected by the model
        input_data = [float(request.form.get(f['name'], 0)) for f in FEATURES]
        
        # Reshape for single sample prediction
        features_array = np.array([input_data])
        
        # Predict
        prediction = model.predict(features_array)[0]
        
        return jsonify({
            'status': 'success',
            'prediction': float(prediction)
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
