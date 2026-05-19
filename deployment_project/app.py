from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# =========================
# LOAD MODELS
# =========================

classification_model = joblib.load(
    'models/random_forest_model.pkl'
)
scaler = joblib.load(
    'models/scaler.pkl'
)
regression_model = joblib.load(
    'models/regression_model.pkl'
)

# =========================
# HOME ROUTE
# =========================

@app.route('/')
def home():

    return render_template(
        'index.html',
        show_result=False
    )

# =========================
# PREDICTION ROUTE
# =========================

@app.route('/predict', methods=['POST'])
def predict():

    try:

        # =========================
        # USER INPUTS
        # =========================

        gender = float(
            request.form['gender']
        )

        age = float(
            request.form['age']
        )

        hypertension = float(
            request.form['hypertension']
        )

        heart_disease = float(
            request.form['heart_disease']
        )

        smoking_history = float(
            request.form['smoking_history']
        )

        bmi = float(
            request.form['bmi']
        )

        blood_glucose_level = float(
            request.form['blood_glucose_level']
        )

        hba1c_level = float(
            request.form['hba1c_level']
        )

        # =========================
        # FEATURE ENGINEERING
        # =========================

        blood_sugar_risk = (
            blood_glucose_level *
            hba1c_level
        )

        risk_score = (
            bmi +
            blood_glucose_level +
            hba1c_level
        )

        bmi_glucose = (
            bmi *
            blood_glucose_level
        )

        age_hypertension = (
            age *
            hypertension
        )

        # =========================
        # CLASSIFICATION FEATURES
        # =========================
        scaled_values = scaler.transform([
    [
        age,
        bmi,
        hba1c_level,
        blood_glucose_level
    ]
])

# Extract scaled columns

        scaled_age = scaled_values[0][0]

        scaled_bmi = scaled_values[0][1]

        scaled_hba1c = scaled_values[0][2]

        scaled_glucose = scaled_values[0][3]

        classification_features = np.array([
    [
        scaled_glucose,
        scaled_hba1c,
        blood_sugar_risk,
        risk_score,
        scaled_age,
        bmi_glucose,
        scaled_bmi,
        hypertension,
        age_hypertension,
        heart_disease,
        smoking_history
    ]
])        


        # =========================
        # CLASSIFICATION PREDICTION
        # =========================

        diabetes_prediction = (
            classification_model.predict(
                classification_features
            )
        )

        if diabetes_prediction[0] == 1:

            diabetes_result = "Diabetic"

            risk_color = "#ef4444"

        else:

            diabetes_result = "Non-Diabetic"

            risk_color = "#22c55e"

        # =========================
        # REGRESSION FEATURES
        # =========================

        regression_features = np.array([
            [
                gender,
                age,
                hypertension,
                heart_disease,
                smoking_history,
                bmi,
                diabetes_prediction[0]
            ]
        ])

        # =========================
        # REGRESSION PREDICTION
        # =========================

        regression_prediction = (
            regression_model.predict(
                regression_features
            )
        )

        return render_template(

            'index.html',

            show_result=True,

            diabetes_result=
            diabetes_result,

            risk_color=
            risk_color,

            hba1c_result=
            f'{regression_prediction[0]:.2f}'
        )

    except Exception as e:

        return render_template(

            'index.html',

            show_result=True,

            diabetes_result='Error',

            risk_color='#ef4444',

            hba1c_result=str(e)
        )

# =========================
# RUN APP
# =========================

if __name__ == '__main__':
    app.run(debug=True)