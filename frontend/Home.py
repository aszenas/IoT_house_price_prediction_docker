import streamlit as st
from services.api_client import (
    get_health,
    get_prediction_statistics,
    get_models,
    get_dataset_statistics
)

st.set_page_config(
    page_title="House Price Prediction",
    layout="wide"
)

def inject_custom_css():
    st.markdown(
        """
        <style>
        .main {
            padding-top: 1rem;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #EAF2FF;
            border: 1px solid #D6E4FF;
            padding: 16px;
            border-radius: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


inject_custom_css()

st.title("House Price Prediction Platform")
st.caption("Simple ML-powered real estate analytics and prediction dashboard")
st.caption("Application version: 1.0.2")

try:
    health = get_health()
    prediction_stats = get_prediction_statistics()
    models = get_models()
    dataset_stats = get_dataset_statistics()

    selected_model = next((m for m in models if m["is_selected"]), None)

    st.success("Backend connection established successfully.")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Predictions",
            prediction_stats["summary"]["total_predictions"]
        )

    with col2:
        st.metric(
            "Dataset Records",
            dataset_stats["summary"]["total_records"]
        )

    with col3:
        st.metric(
            "Selected Model",
            selected_model["model_name"] if selected_model else "N/A"
        )

    with col4:
        st.metric(
            "API Status",
            health["status"]
        )

    st.markdown("---")

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Project Overview")
        st.write(
            """
            This application provides:
            - house price prediction using a trained Ridge Regression model,
            - prediction history and inference analytics,
            - dataset exploration,
            - model performance comparison.
            """
        )

        st.info(
            "Use the sidebar to navigate between prediction, analytics and model performance pages."
        )

    with right:
        st.subheader("Current Model")
        if selected_model:
            st.write(f"**Model name:** {selected_model['model_name']}")
            st.write(f"**Version:** {selected_model['model_version']}")
            st.write(f"**Algorithm:** {selected_model['algorithm']}")
            st.write(f"**Selected:** {selected_model['is_selected']}")
        else:
            st.warning("No selected model found.")

except Exception as exc:
    st.error("The frontend could not connect to the backend API.")