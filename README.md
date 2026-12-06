# Diabetes Risk Prediction (Streamlit + Linear SVM)

An interactive machine learning web application built with **Streamlit** and **scikit-learn** that predicts diabetes risk from 8 clinical measurements using a `StandardScaler` + Linear `SVC` pipeline trained on the Pima Indians Diabetes Dataset.

## Features
- Interactive UI with numeric inputs and sliders for all 8 clinical features (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`).
- Real-time prediction with diabetic vs. non-diabetic probabilities and risk progress bar.
- One-click sample patient profiles in the sidebar for instant testing.
- Automatic loading of `model/diabetes_svm_pipeline.joblib` with fallback retraining from `diabetes.csv`.

## Model Performance
- **Pipeline:** `StandardScaler` -> `SVC(kernel="linear", probability=True, random_state=2)`
- **Train / Test Split:** 80% / 20% stratified (`random_state=2`)
- **Train Accuracy:** 78.66%
- **Test Accuracy:** 77.27%

## Run Locally
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (`kumar0205/Diabetes_prediction`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** -> select `kumar0205/Diabetes_prediction`, branch `main`, and main file path `app.py`, then click **Deploy**.
