"""Interactive Gradio web UI for the Diabetes Prediction SVM model."""

from __future__ import annotations

import html
import math

import gradio as gr
import pandas as pd

from train import FEATURE_COLUMNS, load_or_train_model

PIPELINE, METRICS = load_or_train_model()

CUSTOM_CSS = """
.app-header {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #1e3a8a 0%, #312e81 60%, #0f766e 100%);
    color: #ffffff;
    margin-bottom: 0.75rem;
}
.app-header h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    color: #ffffff;
}
.app-header p {
    margin: 0;
    color: #e0e7ff;
    font-size: 0.95rem;
}
.result-card {
    padding: 1.15rem 1.25rem;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    background: #f8fafc;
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
    font-size: 1.2rem;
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
    font-size: 0.95rem;
    color: #334155;
    margin-bottom: 0.5rem;
}
.result-warning {
    margin-top: 0.65rem;
    padding: 0.55rem 0.75rem;
    border-radius: 8px;
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #92400e;
    font-size: 0.85rem;
}
.disclaimer-box {
    font-size: 0.85rem;
    color: #475569;
    padding: 0.6rem 0.9rem;
    border-radius: 8px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
}
"""

EXAMPLE_CASES = [
    [1, 89, 66, 23, 94, 28.1, 0.167, 21],
    [3, 126, 88, 41, 235, 39.3, 0.704, 27],
    [0, 137, 40, 35, 168, 43.1, 2.288, 33],
    [2, 197, 70, 45, 543, 30.5, 0.158, 53],
]


def _validate_inputs(values: list[float | int | None]) -> list[float]:
    cleaned: list[float] = []
    for name, val in zip(FEATURE_COLUMNS, values):
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            raise gr.Error(f"Please enter a valid number for {name}.")
        num = float(val)
        if num < 0:
            raise gr.Error(f"{name} cannot be negative.")
        cleaned.append(num)
    return cleaned


def predict_diabetes(
    pregnancies: float,
    glucose: float,
    blood_pressure: float,
    skin_thickness: float,
    insulin: float,
    bmi: float,
    diabetes_pedigree_function: float,
    age: float,
) -> tuple[str, dict[str, float]]:
    """Run diabetes prediction using the trained StandardScaler + Linear SVM pipeline."""
    cleaned = _validate_inputs(
        [
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree_function,
            age,
        ]
    )

    features_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    prediction = int(PIPELINE.predict(features_df)[0])
    probabilities = PIPELINE.predict_proba(features_df)[0]
    prob_non_diabetic = float(probabilities[0])
    prob_diabetic = float(probabilities[1])

    zero_clinical = [
        label
        for label, value in [
            ("Glucose", cleaned[1]),
            ("Blood Pressure", cleaned[2]),
            ("BMI", cleaned[5]),
        ]
        if value == 0
    ]

    if prediction == 1:
        card_class = "positive"
        title = "Diabetic Risk Detected (Outcome: 1)"
        subtitle = (
            f"The model estimates a <strong>{prob_diabetic * 100:.1f}%</strong> "
            "probability of diabetes based on the entered clinical profile."
        )
    else:
        card_class = "negative"
        title = "Low Diabetes Risk / Non-Diabetic (Outcome: 0)"
        subtitle = (
            f"The model estimates a <strong>{prob_non_diabetic * 100:.1f}%</strong> "
            "probability of being non-diabetic based on the entered clinical profile."
        )

    warning_html = ""
    if zero_clinical:
        joined = html.escape(", ".join(zero_clinical))
        warning_html = (
            f'<div class="result-warning">'
            f"<strong>Note:</strong> {joined} entered as <code>0</code>. "
            "In clinical practice, a value of 0 is treated as missing and may reduce prediction reliability."
            f"</div>"
        )

    card_html = f"""
    <div class="result-card {card_class}">
        <div class="result-title">{title}</div>
        <div class="result-subtitle">{subtitle}</div>
        {warning_html}
    </div>
    """

    confidence = {
        "Non-Diabetic (Outcome 0)": prob_non_diabetic,
        "Diabetic (Outcome 1)": prob_diabetic,
    }
    return card_html, confidence


def _format_metrics_markdown() -> str:
    if not METRICS:
        return "Model metrics unavailable."
    return (
        f"- **Model:** `StandardScaler` + `SVC(kernel='linear', probability=True)`\n"
        f"- **Dataset:** Pima Indians Diabetes Dataset ({METRICS.get('dataset_rows', 768)} samples, 8 features)\n"
        f"- **Train Accuracy:** {METRICS.get('train_accuracy', 0.0) * 100:.2f}%\n"
        f"- **Test Accuracy:** {METRICS.get('test_accuracy', 0.0) * 100:.2f}%\n"
        f"- **Test Precision:** {METRICS.get('test_precision', 0.0) * 100:.2f}%\n"
        f"- **Test Recall:** {METRICS.get('test_recall', 0.0) * 100:.2f}%"
    )


def build_interface() -> gr.Blocks:
    """Create the Gradio Blocks application."""
    with gr.Blocks(title="Diabetes Risk Prediction") as demo:
        gr.HTML(
            """
            <div class="app-header">
                <h1>Diabetes Risk Prediction</h1>
                <p>Interactive machine learning web app powered by a StandardScaler + Linear SVM classifier trained on the Pima Indians Diabetes Dataset.</p>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                gr.Markdown("### Patient Clinical Inputs")
                with gr.Row():
                    pregnancies = gr.Number(
                        label="Pregnancies",
                        value=1,
                        minimum=0,
                        maximum=20,
                        step=1,
                        info="Number of times pregnant (0–20)",
                    )
                    age = gr.Number(
                        label="Age (years)",
                        value=29,
                        minimum=18,
                        maximum=110,
                        step=1,
                        info="Patient age in years",
                    )

                with gr.Row():
                    glucose = gr.Slider(
                        label="Glucose (mg/dL)",
                        minimum=0,
                        maximum=250,
                        step=1,
                        value=117,
                        info="2-hour plasma glucose concentration",
                    )
                    blood_pressure = gr.Slider(
                        label="Blood Pressure (mm Hg)",
                        minimum=0,
                        maximum=150,
                        step=1,
                        value=72,
                        info="Diastolic blood pressure",
                    )

                with gr.Row():
                    skin_thickness = gr.Slider(
                        label="Skin Thickness (mm)",
                        minimum=0,
                        maximum=100,
                        step=1,
                        value=23,
                        info="Triceps skin fold thickness",
                    )
                    insulin = gr.Slider(
                        label="Insulin (mu U/ml)",
                        minimum=0,
                        maximum=850,
                        step=1,
                        value=94,
                        info="2-hour serum insulin",
                    )

                with gr.Row():
                    bmi = gr.Slider(
                        label="BMI (kg/m²)",
                        minimum=0.0,
                        maximum=70.0,
                        step=0.1,
                        value=28.1,
                        info="Body mass index",
                    )
                    dpf = gr.Slider(
                        label="Diabetes Pedigree Function",
                        minimum=0.05,
                        maximum=2.50,
                        step=0.001,
                        value=0.372,
                        info="Genetic/family history likelihood score",
                    )

                with gr.Row():
                    predict_btn = gr.Button("Predict Diabetes Risk", variant="primary")
                    clear_btn = gr.ClearButton(
                        components=[
                            pregnancies,
                            glucose,
                            blood_pressure,
                            skin_thickness,
                            insulin,
                            bmi,
                            dpf,
                            age,
                        ],
                        value="Clear",
                    )

            with gr.Column(scale=5):
                gr.Markdown("### Prediction Result")
                result_html = gr.HTML(
                    value='<div class="result-card"><div class="result-title">Ready to Predict</div><div class="result-subtitle">Adjust the clinical parameters or choose an example below, then click <strong>Predict Diabetes Risk</strong>.</div></div>'
                )
                confidence_label = gr.Label(
                    label="Class Confidence",
                    num_top_classes=2,
                )
                with gr.Accordion("Model & Dataset Metrics", open=False):
                    gr.Markdown(_format_metrics_markdown())

                gr.HTML(
                    '<div class="disclaimer-box"><strong>Medical Disclaimer:</strong> This tool is an educational machine learning demonstration trained on historical data (Pima Indians Diabetes Dataset). It is not a medical device and must not be used for clinical diagnosis.</div>'
                )

        inputs = [
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age,
        ]
        outputs = [result_html, confidence_label]

        gr.Examples(
            examples=EXAMPLE_CASES,
            inputs=inputs,
            outputs=outputs,
            fn=predict_diabetes,
            cache_examples=False,
            label="Sample Patient Profiles (Click to Load & Predict)",
        )

        predict_btn.click(
            fn=predict_diabetes,
            inputs=inputs,
            outputs=outputs,
            api_name="predict",
        )
        clear_btn.add([result_html, confidence_label])

    return demo


demo = build_interface()

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="teal"),
        css=CUSTOM_CSS,
    )
