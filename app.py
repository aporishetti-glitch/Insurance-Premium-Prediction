"""
Flask web app - Live Insurance Premium Prediction
Run:  python app.py      then open  http://127.0.0.1:5000
(First run train_model.py so the model files exist.)
"""

import json

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved model, scaler and column order
model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_columns = joblib.load("feature_columns.joblib")
with open("model_info.json") as f:
    model_info = json.load(f)


def build_features(age, sex, bmi, children, smoker, region):
    """Create the same features used during training."""
    row = {
        "age": age,
        "sex": 1 if sex == "male" else 0,
        "bmi": bmi,
        "children": children,
        "smoker": 1 if smoker == "yes" else 0,
    }
    # one-hot region
    for r in ["northeast", "northwest", "southeast", "southwest"]:
        row["region_" + r] = 1 if region == r else 0
    # engineered features
    row["bmi_smoker"] = bmi * row["smoker"]
    row["obese"] = 1 if bmi >= 30 else 0
    row["obese_smoker"] = row["obese"] * row["smoker"]
    row["age_smoker"] = age * row["smoker"]
    row["age2"] = age ** 2
    return pd.DataFrame([row])[feature_columns]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    form = {"age": "", "sex": "male", "bmi": "", "children": "0",
            "smoker": "no", "region": "southwest"}
    if request.method == "POST":
        try:
            form = {k: request.form[k] for k in form}
            age = float(form["age"])
            bmi = float(form["bmi"])
            children = int(form["children"])
            if not (18 <= age <= 100) or not (10 <= bmi <= 60) or children < 0:
                raise ValueError("Please enter realistic values.")
            X = build_features(age, form["sex"], bmi, children, form["smoker"], form["region"])
            X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_columns)
            log_pred = model.predict(X_scaled)[0]
            prediction = round(float(np.expm1(log_pred)), 2)  # back to dollars
        except Exception as e:
            error = "Invalid input: " + str(e)
    return render_template("index.html", prediction=prediction, error=error,
                           form=form, info=model_info)


if __name__ == "__main__":
    app.run(debug=True)
