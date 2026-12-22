# ============================================================
# pages/predict.py — Real-Time Prediction Page
# ============================================================
"""
Allows users to input transaction features and get instant
fraud predictions with confidence scores from trained models.
"""

import streamlit as st
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_metrics():
    """Load model metrics for display."""
    mf = PROJECT_ROOT / "models" / "model_metrics.json"
    if mf.exists():
        return json.loads(mf.read_text())
    return {}


def _get_available_models():
    """Check which models are saved on disk."""
    models_dir = PROJECT_ROOT / "models"
    available = {}
    model_map = {
        "lr": ("logistic_regression", "Logistic Regression"),
        "rf": ("random_forest", "Random Forest"),
        "dt": ("decision_tree", "Decision Tree"),
    }
    for key, (folder, name) in model_map.items():
        path = models_dir / folder
        if path.exists() and any(path.iterdir()):
            available[key] = name
    return available


def _predict_local(features: dict, model_key: str):
    """
    Score a transaction with the saved MLlib models, read straight from the
    parquet node files Spark wrote. No JVM is needed: the Streamlit Cloud
    container has no Java, so loading the models through PySpark raised
    "JAVA_GATEWAY_EXITED". Returns (prediction, probability).
    """
    try:
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        from spark_model_reader import predict as read_saved_model
        return read_saved_model(model_key, features)
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None


def render():
    st.markdown("""
    <div style='padding: 20px 0 10px 0;'>
        <h1 style='font-size: 2rem; font-weight: 700;
            background: linear-gradient(135deg, #6C63FF, #00D4AA);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
            🔮 Fraud Prediction
        </h1>
        <p style='color: #888;'>Input transaction details to get an instant fraud assessment</p>
    </div>
    """, unsafe_allow_html=True)

    available_models = _get_available_models()

    if not available_models:
        st.warning("⚠️ No trained models found. Run the pipeline first:")
        st.code("python scripts/run_pipeline.py", language="bash")
        return

    # Model selection
    model_key = st.selectbox(
        "Select Model",
        options=list(available_models.keys()),
        format_func=lambda k: available_models[k],
    )

    st.caption(
        "Scores come from the trained MLlib models saved in models/, read directly "
        "from their parquet trees. The gradient-boosted model is not offered here "
        "because its raw-score transform is Spark-specific."
    )

    # Show model metrics
    metrics = _load_metrics()
    if model_key in metrics:
        m = metrics[model_key]
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [
            ("Accuracy", "accuracy"), ("Precision", "precision"),
            ("Recall", "recall"), ("F1", "f1_score"), ("AUC", "roc_auc")
        ]):
            col.metric(label, f"{m.get(key, 0):.4f}")

    st.divider()

    # Feature input form
    st.markdown("<div class='section-header'>Enter Transaction Features</div>",
                unsafe_allow_html=True)

    features = {}
    cols_per_row = 4

    # PCA features in grid
    pca_features = [f"V{i}" for i in range(1, 29)]
    for row_start in range(0, len(pca_features), cols_per_row):
        cols = st.columns(cols_per_row)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx < len(pca_features):
                feat = pca_features[idx]
                features[feat] = col.number_input(
                    feat, value=0.0, step=0.1, format="%.4f", key=f"pred_{feat}"
                )

    # Amount
    st.markdown("---")
    features["Amount"] = st.number_input(
        "💰 Transaction Amount ($)", value=100.0, min_value=0.0,
        max_value=30000.0, step=10.0, format="%.2f"
    )

    # Predict button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict Transaction", use_container_width=True):
        with st.spinner("Running prediction..."):
            prediction, probability = _predict_local(features, model_key)

        if prediction is not None:
            if prediction == 0:
                st.markdown(f"""
                <div class='prediction-legit'>
                    <h2 style='color: #2ED573; margin: 0;'>✅ LEGITIMATE</h2>
                    <p style='color: #AAA; font-size: 1.1rem; margin-top: 12px;'>
                        This transaction appears to be legitimate.
                    </p>
                    <p style='color: #2ED573; font-size: 1.4rem; font-weight: 700;'>
                        Confidence: {(1 - probability) * 100:.1f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='prediction-fraud'>
                    <h2 style='color: #FF4757; margin: 0;'>🚨 FRAUDULENT</h2>
                    <p style='color: #AAA; font-size: 1.1rem; margin-top: 12px;'>
                        This transaction has been flagged as potentially fraudulent.
                    </p>
                    <p style='color: #FF4757; font-size: 1.4rem; font-weight: 700;'>
                        Fraud Probability: {probability * 100:.1f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # Quick test buttons
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("🧪 Quick Test — Use Sample Data"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Legitimate Sample**")
            st.json({"V1": 1.2, "V2": 0.5, "V14": 0.3, "Amount": 49.99})
        with col2:
            st.markdown("**Fraud Sample**")
            st.json({"V1": -2.5, "V3": -3.1, "V14": -5.2, "V17": -4.1, "Amount": 899.50})
