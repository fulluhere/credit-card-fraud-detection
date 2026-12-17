

"""
Streamlit dashboard for Credit Card Fraud Detection.

Run:
    python -m streamlit run app/streamlit_app.py
"""

import json
import os
import urllib.request
import urllib.error
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

SAMPLES_PATH = (
    BASE_DIR / "data" / "processed" / "demo_transactions.json"
)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# --------------------------------------------------
# 2. Initialize input values
# --------------------------------------------------

input_keys = ["Time", "Amount"] + [
    f"V{i}" for i in range(1, 29)
]

for feature in input_keys:
    if feature not in st.session_state:
        st.session_state[feature] = 0.0

if "selected_sample" not in st.session_state:
    st.session_state.selected_sample = None


# --------------------------------------------------
# 3. Load sample transactions
# --------------------------------------------------

def load_sample(sample_name, samples):

    sample_features = samples[sample_name]["features"]

    for feature in input_keys:
        st.session_state[feature] = float(
            sample_features[feature]
        )

    st.session_state.selected_sample = sample_name


# --------------------------------------------------
# 4. Dashboard heading
# --------------------------------------------------

st.title("💳 Credit Card Fraud Detection")

st.write(
    "An ML-powered dashboard that estimates the probability "
    "of a credit card transaction being fraudulent."
)

st.info(
    "Portfolio prototype using anonymized PCA features. "
    "Not connected to a bank or live payment system."
)


# --------------------------------------------------
# 5. API connection
# --------------------------------------------------

try:

    with urllib.request.urlopen(
        f"{API_URL}/health", timeout=3
    ) as response:

        health_data = json.loads(
            response.read().decode()
        )

    st.success(
        f"API Connected | Model: {health_data['model']} | "
        f"Features: {health_data['n_features']}"
    )

    if not health_data.get("shap_enabled", False):
        st.warning("SHAP explanations are not enabled.")

except Exception:

    st.error(
        "Cannot connect to FastAPI. Start it using: "
        "python -m uvicorn api.main:app --reload"
    )

    st.stop()


# --------------------------------------------------
# 6. Read demo transactions
# --------------------------------------------------

try:

    with open(SAMPLES_PATH, "r") as file:
        samples = json.load(file)

except Exception as error:

    st.error(f"Could not load demo transactions: {error}")
    st.stop()


# --------------------------------------------------
# 7. Sample transaction buttons
# --------------------------------------------------

st.header("Try Sample Transactions")

st.write(
    "Load real examples from the held-out test dataset."
)

sample_col1, sample_col2 = st.columns(2)

with sample_col1:

    if st.button(
        "Load Legitimate Sample",
        use_container_width=True
    ):

        load_sample("legitimate", samples)

with sample_col2:

    if st.button(
        "Load Fraud Sample",
        use_container_width=True
    ):

        load_sample("fraud", samples)


if st.session_state.selected_sample == "legitimate":

    st.success(
        "Legitimate test example loaded. "
        "Click Analyze Transaction below."
    )

elif st.session_state.selected_sample == "fraud":

    st.warning(
        "Fraud test example loaded. "
        "Click Analyze Transaction below."
    )


# --------------------------------------------------
# 8. Transaction input form
# --------------------------------------------------

st.divider()

st.header("Transaction Details")

st.caption(
    "Time is seconds elapsed since the first transaction. "
    "V1 to V28 are anonymized PCA features."
)

with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    with col1:

        transaction_time = st.number_input(
            "Time (seconds elapsed)",
            min_value=0.0,
            step=1.0,
            key="Time"
        )

    with col2:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            step=1.0,
            key="Amount"
        )

    st.subheader("PCA Features")

    left_col, right_col = st.columns(2)

    features = {}

    for i in range(1, 29):

        feature_name = f"V{i}"

        target_col = (
            left_col if i % 2 != 0 else right_col
        )

        with target_col:

            features[feature_name] = st.number_input(
                feature_name,
                step=0.01,
                format="%.6f",
                key=feature_name
            )

    submitted = st.form_submit_button(
        "Analyze Transaction",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# 9. Send prediction request
# --------------------------------------------------

if submitted:

    transaction = {
        "Time": transaction_time,
        "Amount": amount,
        **features
    }

    # Only show dataset ground truth if inputs still
    # exactly match the originally loaded demo sample.
    selected = st.session_state.selected_sample

    if selected is not None:

        original_features = samples[selected]["features"]

        if any(
            float(transaction[key]) != float(original_features[key])
            for key in input_keys
        ):
            st.session_state.selected_sample = None
            selected = None

    request_data = json.dumps(
        transaction
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{API_URL}/predict",
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:

        with st.spinner("Analyzing transaction..."):

            with urllib.request.urlopen(
                request, timeout=30
            ) as response:

                result = json.loads(
                    response.read().decode()
                )

        st.divider()

        st.header("Prediction Result")

        probability = result["fraud_probability"]
        threshold = result["threshold_used"]
        is_fraud = result["is_fraud"]

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )

        st.progress(
            min(max(probability, 0.0), 1.0)
        )

        if is_fraud:

            st.error(
                "Potential Fraud Detected",
                icon="🚨"
            )

            st.write(
                "The estimated fraud probability is at or "
                "above the selected decision threshold."
            )

        else:

            st.success(
                "Transaction Classified as Legitimate",
                icon="✅"
            )

            st.write(
                "The estimated fraud probability is below "
                "the selected decision threshold."
            )

        st.caption(
            "This is a model prediction, not a guarantee "
            "that a transaction is safe or fraudulent."
        )

        # Show actual label only for unchanged demo examples
        if selected is not None:

            actual_class = samples[selected]["actual_class"]

            st.info(
                f"Dataset ground truth for this sample: "
                f"{'FRAUD' if actual_class == 1 else 'LEGITIMATE'}"
            )

        # --------------------------------------------------
        # 10. SHAP explainability
        # --------------------------------------------------

        st.divider()

        st.header("SHAP Explainability")

        st.write(
            "These are the five features with the largest "
            "absolute SHAP contributions for this prediction."
        )

        shap_features = result.get("top_shap_features", [])

        if shap_features:

            shap_df = pd.DataFrame(shap_features)

            shap_df["Direction"] = shap_df["direction"].map({
                "towards_fraud": "Towards fraud",
                "away_from_fraud": "Away from fraud",
                "no_effect": "No effect"
            })

            shap_df = shap_df.rename(columns={
                "feature": "Feature",
                "value": "Input Value",
                "shap_value": "SHAP Contribution"
            })

            st.dataframe(
                shap_df[
                    [
                        "Feature",
                        "Input Value",
                        "SHAP Contribution",
                        "Direction"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Positive contributions push the model output "
                "towards fraud; negative contributions push it "
                "away from fraud. SHAP contributions describe "
                "model behavior, not real-world causes."
            )

            st.subheader("Feature Contribution Chart")

            chart_df = shap_df.set_index("Feature")[
                "SHAP Contribution"
            ]

            st.bar_chart(chart_df)

        else:

            st.warning(
                "SHAP explanations were not returned by the API."
            )

    except urllib.error.HTTPError as error:

        details = error.read().decode(errors="replace")

        st.error(
            f"API returned HTTP {error.code}: {details}"
        )

    except urllib.error.URLError as error:

        st.error(
            f"Could not reach the API: {error.reason}"
        )

    except Exception as error:

        st.error(f"Unexpected error: {error}")
