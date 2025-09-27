from flask import Flask, render_template, request
import numpy as np
import joblib

# Load trained model
model = joblib.load("model/crop_model.pkl")

# Create Flask app
app = Flask(__name__)

@app.route('/home')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect form data
    N = float(request.form['N'])
    P = float(request.form['P'])
    K = float(request.form['K'])
    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    ph = float(request.form['ph'])
    rainfall = float(request.form['rainfall'])

    # Prepare input for model
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = model.predict(features)

    return render_template('result.html', crop=prediction[0])

if __name__ == "__main__":
    app.run(debug=True)
