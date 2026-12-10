import pandas as pd
import plotly.express as px
import streamlit as st
import requests

from services.api_client import (
    get_models,
    get_model_metrics,
    get_model_evaluations
)


st.set_page_config(
    page_title="Model Performance",
    layout="wide"
)

st.title("Model Performance")
st.caption("Compare trained models and evaluate prediction accuracy.")

try:
    models = get_models()

    selected = next(
        (model for model in models if model["is_selected"]),
        None
    )

    if selected is None:
        st.warning("No selected model available.")
        st.stop()

    st.subheader("Selected Model")

    st.write(
        f"**{selected['model_name']}** · "
        f"Version {selected['model_version']} · "
        f"{selected['algorithm']}"
    )

    metrics_df = pd.DataFrame(get_model_metrics())

    test_metrics = metrics_df[
        (metrics_df["model_id"] == selected["model_id"])
        & (metrics_df["split_type"] == "test")
    ]

    if not test_metrics.empty:
        test = test_metrics.iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric("Test MAE", f"${test['mae']:,.0f}")
        c2.metric("Test RMSE", f"${test['rmse']:,.0f}")
        c3.metric("Test R²", f"{test['r2']:.4f}")

    st.divider()

    st.subheader("Model Comparison")

    metric = st.selectbox(
        "Performance Metric",
        ["mae", "rmse", "r2"]
    )

    fig = px.bar(
        metrics_df,
        x="split_type",
        y=metric,
        color="model_name",
        barmode="group",
        color_discrete_sequence=[
            "#1D4ED8",
            "#93C5FD"
        ],
        category_orders={
            "split_type": [
                "train", "validation", "test"
            ]
        },
        labels={
            "split_type": "Dataset Split",
            "model_name": "Model",
            metric: metric.upper()
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Only the selected model was evaluated "
        "on the independent test dataset."
    )

    st.divider()

    st.subheader("Test Set Evaluation")

    evaluations = get_model_evaluations(
        limit=5000,
        model_id=selected["model_id"]
    )

    df = pd.DataFrame(evaluations["records"])

    if not df.empty:

        left, right = st.columns(2)

        with left:
            st.markdown("**Actual vs. Predicted**")

            fig = px.scatter(
                df,
                x="actual_price",
                y="predicted_price",
                opacity=0.45,
                color_discrete_sequence=["#2563EB"],
                labels={
                    "actual_price": "Actual Price (USD)",
                    "predicted_price": "Predicted Price (USD)"
                }
            )

            min_value = min(
                df["actual_price"].min(),
                df["predicted_price"].min()
            )

            max_value = max(
                df["actual_price"].max(),
                df["predicted_price"].max()
            )

            fig.add_shape(
                type="line",
                x0=min_value,
                y0=min_value,
                x1=max_value,
                y1=max_value,
                line={
                    "color": "#64748B",
                    "dash": "dash"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:
            st.markdown("**Residual Distribution**")

            fig = px.histogram(
                df,
                x="residual",
                nbins=50,
                color_discrete_sequence=["#60A5FA"],
                labels={
                    "residual": "Actual − Predicted (USD)"
                }
            )

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="#64748B"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.caption(
            f"Displaying {len(df):,} test predictions "
            f"out of {evaluations['total']:,}."
        )

    else:
        st.info("No evaluation records available.")

except requests.RequestException:
    st.error("Could not retrieve model performance data.")