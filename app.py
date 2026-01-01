from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/heart_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

@app.route("/")
def home():
    return "Heart Disease Risk Prediction API is running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([
        data["age"],
        data["sex"],
        data["cp"],
        data["trestbps"],
        data["chol"],
        data["fbs"],
        data["restecg"],
        data["thalach"],
        data["exang"],
        data["oldpeak"],
        data["slope"],
        data["ca"],
        data["thal"]
    ]).reshape(1, -1)

    features_scaled = scaler.transform(features)
    risk = model.predict_proba(features_scaled)[0][1]

    return jsonify({
        "heart_disease_risk_percent": round(risk * 100, 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
