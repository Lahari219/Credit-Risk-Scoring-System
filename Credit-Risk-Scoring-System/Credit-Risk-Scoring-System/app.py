from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# ----------------------------
# Load Model Files
# ----------------------------

MODEL_PATH = "model/credit_model.pkl"
SCALER_PATH = "model/scaler.pkl"
ENCODER_PATH = "model/label_encoders.pkl"
FEATURE_PATH = "model/feature_columns.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoders = joblib.load(ENCODER_PATH)
feature_columns = joblib.load(FEATURE_PATH)

# ----------------------------
# Prediction History
# ----------------------------

prediction_history = []


# ----------------------------
# Home Page
# ----------------------------

@app.route("/")
def home():
    return render_template(
        "index.html",
        history=prediction_history
    )


# ----------------------------
# Prediction Route
# ----------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = request.form["gender"]
        married = request.form["married"]
        dependents = request.form["dependents"]
        education = request.form["education"]
        self_employed = request.form["self_employed"]

        applicant_income = float(request.form["applicant_income"])
        coapplicant_income = float(request.form["coapplicant_income"])

        loan_amount = float(request.form["loan_amount"])

        loan_term = float(request.form["loan_term"])

        credit_history = float(request.form["credit_history"])

        property_area = request.form["property_area"]

        input_data = pd.DataFrame({

            "Gender":[gender],
            "Married":[married],
            "Dependents":[dependents],
            "Education":[education],
            "Self_Employed":[self_employed],
            "ApplicantIncome":[applicant_income],
            "CoapplicantIncome":[coapplicant_income],
            "LoanAmount":[loan_amount],
            "Loan_Amount_Term":[loan_term],
            "Credit_History":[credit_history],
            "Property_Area":[property_area]

        })


        # ----------------------------
        # Encode Categorical Columns
        # ----------------------------

        for column in label_encoders:

            if column != "Loan_Status":

                encoder = label_encoders[column]

                input_data[column] = encoder.transform(input_data[column])


        input_data = input_data[feature_columns]

        scaled_input = scaler.transform(input_data)

        prediction = model.predict(scaled_input)[0]

        probability = model.predict_proba(scaled_input)[0]

        confidence = round(np.max(probability) * 100,2)

        approve_probability = round(probability[1]*100,2)

        reject_probability = round(probability[0]*100,2)
                # ---------------------------------
        # Risk Score Calculation
        # ---------------------------------

        if prediction == 1:

            risk_score = int(70 + (approve_probability * 0.30))

            risk_level = "Low Risk"

            recommendation = "Loan Approved"

            risk_color = "green"

            default_probability = reject_probability

        else:

            risk_score = int(reject_probability * 0.70)

            risk_level = "High Risk"

            recommendation = "Loan Rejected"

            risk_color = "red"

            default_probability = reject_probability


        history = {

            "score": risk_score,
            "risk": risk_level,
            "recommendation": recommendation

        }

        prediction_history.insert(0, history)

        if len(prediction_history) > 10:
            prediction_history.pop()


        return render_template(

            "index.html",

            risk_score=risk_score,

            risk_level=risk_level,

            recommendation=recommendation,

            confidence=confidence,

            default_probability=default_probability,

            risk_color=risk_color,

            history=prediction_history

        )

    except Exception as e:

        return render_template(

            "index.html",

            error=str(e),

            history=prediction_history

        )


# ---------------------------------
# Run Application
# ---------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )