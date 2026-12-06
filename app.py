"""Interactive Streamlit web UI for the Diabetes Prediction SVM model."""

from __future__ import annotations

import html
import math
from typing import Any

import pandas as pd
import streamlit as st

from train import FEATURE_COLUMNS, load_or_train_model

PRESET_PROFILES: dict[str, dict[str, float | int]] = {
    "Low Risk (Non-Diabetic)": {
        "Pregnancies": 1,
        "Glucose": 89,
        "BloodPressure": 66,
        "SkinThickness": 23,
        "Insulin": 94,
        "BMI": 28.1,
        "DiabetesPedigreeFunction": 0.167,
        "Age": 21,
    },
    "Borderline Profile": {
        "Pregnancies": 3,
        "Glucose": 126,
        "BloodPressure": 88,
        "SkinThickness": 41,
        "Insulin": 235,
        "BMI": 39.3,
        "DiabetesPedigreeFunction": 0.704,
        "Age": 27,
    },
    "High Risk (Diabetic)": {
        "Pregnancies": 0,
        "Glucose": 137,
        "BloodPressure": 40,
        "SkinThickness": 35,
        "Insulin": 168,
        "BMI": 43.1,
        "DiabetesPedigreeFunction": 2.288,
        "Age": 33,
    },
    "Elevated Glucose (Diabetic)": {
        "Pregnancies": 2,
        "Glucose": 197,
        "BloodPressure": 70,
        "SkinThickness": 45,
        "Insulin": 543,
        "BMI": 30.5,
        "DiabetesPedigreeFunction": 0.158,
        "Age": 53,
    },
}

DEFAULT_INPUTS: dict[str, float | int] = {
    "Pregnancies": 1,
    "Glucose": 117,
    "BloodPressure": 72,
    "SkinThickness": 23,
    "Insulin": 94,
    "BMI": 28.1,
    "DiabetesPedigreeFunction": 0.372,
    "Age": 29,
}


@st.cache_resource
def get_model() -> tuple[Any, dict[str, Any]]:
    """Load the saved SVM pipeline or retrain cleanly from diabetes.csv."""
    return load_or_train_model()


def validate_inputs(values: dict[str, float | int]) -> dict[str, float]:
    """Validate feature values before running inference."""
    cleaned: dict[str, float] = {}
    for name in FEATURE_COLUMNS:
        raw = values.get(name)
        if raw is None or (isinstance(raw, float) and (math.isnan(raw) or math.isinf(raw))):
            raise ValueError(f"Please enter a valid number for {name}.")
        num = float(raw)
        if num < 0:
            raise ValueError(f"{name} cannot be negative.")
        cleaned[name] = num
    return cleaned


def predict_from_features(
    pipeline: Any,
    values: dict[str, float | int],
) -> dict[str, Any]:
    """Run diabetes risk prediction and return outcome, probabilities, and warnings."""
    cleaned = validate_inputs(values)
    features_df = pd.DataFrame([[cleaned[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    prediction = int(pipeline.predict(features_df)[0])
    probabilities = pipeline.predict_proba(features_df)[0]

    zero_clinical = [
        label
        for label, key in [
            ("Glucose", "Glucose"),
            ("Blood Pressure", "BloodPressure"),
            ("BMI", "BMI"),
        ]
        if cleaned[key] == 0
    ]

    return {
        "prediction": prediction,
        "prob_non_diabetic": float(probabilities[0]),
        "prob_diabetic": float(probabilities[1]),
        "zero_clinical": zero_clinical,
        "inputs": cleaned,
    }


def _init_session_state() -> None:
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "has_predicted" not in st.session_state:
        st.session_state["has_predicted"] = True


def _apply_profile(profile: dict[str, float | int]) -> None:
    for key, val in profile.items():
        st.session_state[key] = val
    st.session_state["has_predicted"] = True


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .hero-banner {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #1e3a8a 0%, #312e81 60%, #0f766e 100%);
            color: #ffffff;
            margin-bottom: 1.25rem;
        }
        .hero-banner h1 {
            margin: 0 0 0.3rem 0;
            font-size: 1.9rem;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            color: #e0e7ff;
            font-size: 0.98rem;
        }
        .result-card {
            padding: 1.15rem 1.3rem;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
            margin-bottom: 1rem;
        }
        .result-card.positive {
            border-left: 6px solid #dc2626;
            background: #fef2f2;
        }
        .result-card.negative {
            border-left: 6px solid #059669;
            background: #ecfdf5;
        }
        .result-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .result-card.positive .result-title {
            color: #991b1b;
        }
        .result-card.negative .result-title {
            color: #065f46;
        }
        .result-subtitle {
            font-size: 0.96rem;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the Streamlit Diabetes Prediction UI."""
    st.set_page_config(
        page_title="Diabetes Risk Prediction",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()
    _init_session_state()

    pipeline, metrics = get_model()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>Diabetes Risk Prediction</h1>
            <p>Interactive machine learning web app powered by a StandardScaler + Linear SVM classifier trained on the Pima Indians Diabetes Dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Sample Patient Profiles")
        st.caption("Click a preset to load clinical values and view the prediction.")
        for label, profile in PRESET_PROFILES.items():
            st.button(
                label,
                width="stretch",
                on_click=_apply_profile,
                args=(profile,),
            )

        st.divider()
        st.subheader("Model Performance")
        if metrics:
            st.markdown(
                f"- **Algorithm:** Linear SVM (`SVC`)\n"
                f"- **Dataset:** {metrics.get('dataset_rows', 768)} rows, 8 features\n"
                f"- **Train Accuracy:** `{metrics.get('train_accuracy', 0.0) * 100:.2f}%`\n"
                f"- **Test Accuracy:** `{metrics.get('test_accuracy', 0.0) * 100:.2f}%`\n"
                f"- **Test Precision:** `{metrics.get('test_precision', 0.0) * 100:.2f}%`\n"
                f"- **Test Recall:** `{metrics.get('test_recall', 0.0) * 100:.2f}%`"
            )

        st.divider()
        st.info(
            "**Medical Disclaimer:** This app is an educational ML demo trained on historical data "
            "(Pima Indians Diabetes Dataset). It is not a medical device or clinical diagnosis."
        )

    col_inputs, col_results = st.columns([1.2, 1.0], gap="large")

    with col_inputs:
        st.subheader("Patient Clinical Inputs")

        row1_a, row1_b = st.columns(2)
        with row1_a:
            st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                step=1,
                key="Pregnancies",
                help="Number of times pregnant (0–20)",
            )
        with row1_b:
            st.number_input(
                "Age (years)",
                min_value=18,
                max_value=110,
                step=1,
                key="Age",
                help="Patient age in years",
            )

        row2_a, row2_b = st.columns(2)
        with row2_a:
            st.slider(
                "Glucose (mg/dL)",
                min_value=0,
                max_value=250,
                step=1,
                key="Glucose",
                help="2-hour plasma glucose concentration",
            )
        with row2_b:
            st.slider(
                "Blood Pressure (mm Hg)",
                min_value=0,
                max_value=150,
                step=1,
                key="BloodPressure",
                help="Diastolic blood pressure",
            )

        row3_a, row3_b = st.columns(2)
        with row3_a:
            st.slider(
                "Skin Thickness (mm)",
                min_value=0,
                max_value=100,
                step=1,
                key="SkinThickness",
                help="Triceps skin fold thickness",
            )
        with row3_b:
            st.slider(
                "Insulin (mu U/ml)",
                min_value=0,
                max_value=850,
                step=1,
                key="Insulin",
                help="2-hour serum insulin",
            )

        row4_a, row4_b = st.columns(2)
        with row4_a:
            st.slider(
                "BMI (kg/m²)",
                min_value=0.0,
                max_value=70.0,
                step=0.1,
                key="BMI",
                help="Body mass index",
            )
        with row4_b:
            st.slider(
                "Diabetes Pedigree Function",
                min_value=0.05,
                max_value=2.50,
                step=0.001,
                format="%.3f",
                key="DiabetesPedigreeFunction",
                help="Genetic/family history likelihood score",
            )

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            if st.button("Predict Diabetes Risk", type="primary", width="stretch"):
                st.session_state["has_predicted"] = True
        with btn_col2:
            st.button(
                "Reset Defaults",
                width="stretch",
                on_click=_apply_profile,
                args=(DEFAULT_INPUTS,),
            )

    with col_results:
        st.subheader("Prediction Result")
        current_values = {col: st.session_state[col] for col in FEATURE_COLUMNS}
        result = predict_from_features(pipeline, current_values)

        prob_diabetic = result["prob_diabetic"]
        prob_non_diabetic = result["prob_non_diabetic"]

        if result["prediction"] == 1:
            card_class = "positive"
            title = "Diabetic Risk Detected (Outcome: 1)"
            subtitle = (
                f"Estimated diabetes probability: <strong>{prob_diabetic * 100:.1f}%</strong> "
                "based on the entered clinical profile."
            )
        else:
            card_class = "negative"
            title = "Low Diabetes Risk / Non-Diabetic (Outcome: 0)"
            subtitle = (
                f"Estimated non-diabetic probability: <strong>{prob_non_diabetic * 100:.1f}%</strong> "
                "based on the entered clinical profile."
            )

        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div class="result-title">{title}</div>
                <div class="result-subtitle">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["zero_clinical"]:
            joined = html.escape(", ".join(result["zero_clinical"]))
            st.warning(
                f"**Note:** {joined} entered as `0`. In clinical practice, `0` represents a missing "
                "measurement in this dataset and may reduce prediction reliability."
            )

        m1, m2 = st.columns(2)
        m1.metric("Diabetic Probability", f"{prob_diabetic * 100:.1f}%")
        m2.metric("Non-Diabetic Probability", f"{prob_non_diabetic * 100:.1f}%")

        st.caption("Diabetic Risk Score")
        st.progress(min(max(prob_diabetic, 0.0), 1.0))

        with st.expander("Entered Clinical Profile", expanded=False):
            summary_df = pd.DataFrame(
                [{"Feature": k, "Value": v} for k, v in result["inputs"].items()]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
