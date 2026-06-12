from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load all models and scaler
models = {
    'Logistic Regression': joblib.load('models/logistic.pkl'),
    'Decision Tree':       joblib.load('models/decision_tree.pkl'),
    'Random Forest':       joblib.load('models/random_forest.pkl'),
    'SVM':                 joblib.load('models/svm.pkl')
}
scaler = joblib.load('models/scaler.pkl')

# Model accuracies (from our training results)
model_accuracies = {
    'Logistic Regression': '75.95%',
    'Decision Tree':       '63.29%',
    'Random Forest':       '65.82%',
    'SVM':                 '74.68%'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    absences  = float(request.form['absences'])
    failures  = float(request.form['failures'])
    age       = float(request.form['age'])
    goout     = float(request.form['goout'])
    health    = float(request.form['health'])
    model_choice = request.form['model_choice']

    features = np.array([[absences, failures, age, goout, health]])
    features_scaled = scaler.transform(features)

    model = models[model_choice]
    prediction = model.predict(features_scaled)[0]
    result = 'PASS ✅' if prediction == 1 else 'FAIL ❌'
    accuracy = model_accuracies[model_choice]

    return render_template('index.html',
                           prediction=result,
                           selected_model=model_choice,
                           accuracy=accuracy)

if __name__ == '__main__':
    app.run(debug=False)