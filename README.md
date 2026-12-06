---
title: Diabetes Prediction
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Diabetes Risk Prediction (Linear SVM)

An interactive web application built with **Gradio** and **scikit-learn** that predicts diabetes risk from 8 diagnostic measurements using a `StandardScaler` + Linear `SVC` pipeline trained on the Pima Indians Diabetes Dataset.

## Features
- Interactive UI with sliders and numeric inputs for all 8 clinical features (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`).
- Real-time prediction with class probabilities (`Diabetic` vs `Non-Diabetic`).
- One-click sample patient profiles for quick testing.
- Automatic model artifact loading (`model/diabetes_svm_pipeline.joblib`) with fallback retraining from `diabetes.csv`.

## Model Performance
- **Pipeline:** `StandardScaler` -> `SVC(kernel="linear", probability=True, random_state=2)`
- **Train / Test Split:** 80% / 20% stratified (`random_state=2`)
- **Train Accuracy:** 78.66%
- **Test Accuracy:** 77.27%

## Run Locally
```bash
pip install -r requirements.txt
python train.py
python app.py
```
