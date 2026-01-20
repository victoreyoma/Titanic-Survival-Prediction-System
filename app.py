# app.py

from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the model securely using absolute paths
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'titanic_survival_model.pkl')

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: Model file not found. Please run model_development.py first.")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = None
    result_class = ""

    if request.method == 'POST':
        try:
            # Get values from form
            pclass = int(request.form['Pclass'])
            sex = int(request.form['Sex']) # 0 for Male, 1 for Female
            age = float(request.form['Age'])
            sibsp = int(request.form['SibSp'])
            fare = float(request.form['Fare'])

            # Create input array (Must match the order in model_development.py)
            # Order: Pclass, Sex, Age, SibSp, Fare
            input_data = np.array([[pclass, sex, age, sibsp, fare]])

            # Predict
            prediction = model.predict(input_data)[0]

            if prediction == 1:
                prediction_text = "SURVIVED"
                result_class = "survived"
            else:
                prediction_text = "DID NOT SURVIVE"
                result_class = "died"

        except Exception as e:
            prediction_text = f"Error: {e}"

    return render_template('index.html', prediction=prediction_text, result_class=result_class)

if __name__ == '__main__':
    app.run(debug=True)