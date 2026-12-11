import pandas as pd
import plotly.express as px
import streamlit as st
import requests

from services.api_client import (
    get_predictions,
    get_prediction_statistics
)


st.set_page_config(
    page_title="Prediction History",
    layout="wide"
)

st.title("Prediction History")
st.caption(
    "Explore previous predictions and backend performance."
)


try:
    stats = get_prediction_statistics()
    summary = stats["summary"]

    average_price = summary["average_predicted_price"]
    average_time = summary["average_inference_time_ms"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Predictions",
        summary["total_predictions"]
    )

    c2.metric(
        "Average Price",
        f"${average_price:,.0f}"
        if average_price is not None else "N/A"
    )

    c3.metric(
        "Average Inference Time",
        f"{average_time:.2f} ms"
        if average_time is not None else "N/A"
    )

    c4.metric(
        "Backend Instances",
        summary["backend_instances"]
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Predictions by Backend")

        backend_df = pd.DataFrame(stats["by_backend"])

        if not backend_df.empty:
            fig = px.bar(
                backend_df,
                x="backend_instance",
                y="prediction_count",
                color_discrete_sequence=["#2563EB"],
                labels={
                    "backend_instance": "Backend",
                    "prediction_count": "Predictions"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No predictions available.")

    with right:
        st.subheader("Daily Activity")

        daily_df = pd.DataFrame(stats["daily_activity"])

        if not daily_df.empty:

            daily_df["date"] = pd.to_datetime(
                daily_df["date"]
            )

            daily_df = daily_df.sort_values("date")

            daily_df["formatted_date"] = (
                daily_df["date"].dt.strftime("%Y. %m. %d.")
            )

            fig = px.line(
                daily_df,
                x="formatted_date",
                y="prediction_count",
                markers=True,
                color_discrete_sequence=["#2563EB"],
                labels={
                    "formatted_date": "Date",
                    "prediction_count": "Predictions"
                }
            )

            fig.update_traces(
                line=dict(width=3),
                marker=dict(size=8)
            )

            fig.update_xaxes(type="category")

            fig.update_yaxes(
                rangemode="tozero",
                dtick=1
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No activity available.")

    st.divider()

    st.subheader("Recent Predictions")

    limit = st.selectbox(
        "Number of records",
        options=[10, 25, 50, 100, 500],
        index=2
    )

    records = get_predictions(limit=limit)

    if records:
        df = pd.json_normalize(records)

        df["created_at"] = pd.to_datetime(
            df["created_at"],
            utc=True
        ).dt.tz_convert("Europe/Budapest").dt.strftime(
    "%Y. %m. %d. %H:%M:%S"
)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "inference_id": "ID",
                "predicted_price": st.column_config.NumberColumn(
                    "Predicted Price",
                    format="dollar"
                ),
                "inference_time_ms": st.column_config.NumberColumn(
                    "Inference Time (ms)",
                    format="%.2f"
                ),
                "model_name": "Model",
                "model_version": "Version",
                "backend_instance": "Backend Instance",
                "created_at": "Created At (CET/CEST)"
            }
        )

    else:
        st.info("No predictions have been created yet.")

except requests.RequestException:
    st.error("Could not retrieve prediction data from the backend.")