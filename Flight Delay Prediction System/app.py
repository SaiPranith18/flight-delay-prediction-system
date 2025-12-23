from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

app = Flask(__name__)

# Load or train model
model_file = 'flight_delay_model.pkl'
if os.path.exists(model_file):
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    le_airline = pickle.load(open('le_airline.pkl', 'rb'))
    le_origin = pickle.load(open('le_origin.pkl', 'rb'))
    le_dest = pickle.load(open('le_dest.pkl', 'rb'))
else:
    # If model doesn't exist, we'll need to train it (handled in train_model.py)
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text="Model not trained yet. Please run train_model.py first.")
    
    # Get form data
    airline = request.form['airline']
    origin = request.form['origin']
    dest = request.form['dest']
    scheduled_dep = float(request.form['scheduled_dep'])
    distance = float(request.form['distance'])
    day_of_week = int(request.form['day_of_week'])
    month = int(request.form['month'])
    
    # Encode categorical variables
    try:
        airline_encoded = le_airline.transform([airline])[0]
        origin_encoded = le_origin.transform([origin])[0]
        dest_encoded = le_dest.transform([dest])[0]
    except:
        return render_template('index.html', prediction_text="Invalid input. Please use valid airline, origin, or destination.")
    
    # Prepare input for model
    features = np.array([[airline_encoded, origin_encoded, dest_encoded, 
                         scheduled_dep, distance, day_of_week, month]])
    
    # Make prediction
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]
    
    # Format prediction
    result = "Delayed" if prediction == 1 else "On Time"
    confidence = f"{prob*100:.2f}% probability of delay"
    
    return render_template('index.html', prediction_text=f"Flight is predicted to be {result} ({confidence})")

if __name__ == '__main__':
    app.run(debug=True)