# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model
model_path = os.path.join(os.path.dirname(__file__), 'model', 'titanic_survival_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Get data from form
            pclass = int(request.form['pclass'])
            sex_input = request.form['sex']
            age = float(request.form['age'])
            sibsp = int(request.form['sibsp'])
            fare = float(request.form['fare'])

            # 2. Preprocess Input (Convert Sex to 0 or 1)
            # male = 0, female = 1
            sex = 0 if sex_input == 'male' else 1

            # 3. Create numpy array
            features = np.array([[pclass, sex, age, sibsp, fare]])
            
            # 4. Predict
            prediction = model.predict(features)
            
            # 5. Result
            result_text = "SURVIVED" if prediction[0] == 1 else "DID NOT SURVIVE"
            color_class = "success" if prediction[0] == 1 else "danger"

            return render_template('index.html', prediction_text=f'Prediction: Passenger {result_text}', result_color=color_class)
        
        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)