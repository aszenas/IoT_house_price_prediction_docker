import pandas as pd
import plotly.express as px
import streamlit as st
import requests

from services.api_client import (
    get_dataset,
    get_dataset_statistics
)


st.set_page_config(
    page_title="Dataset Analytics",
    layout="wide"
)

st.title("Dataset Analytics")
st.caption("King County real estate sales data from 2014–2015.")

try:
    stats = get_dataset_statistics()
    summary = stats["summary"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{summary['total_records']:,}"
    )

    c2.metric(
        "Unique ZIP Codes",
        summary["unique_zipcodes"]
    )

    c3.metric(
        "Average Sale Price",
        f"${summary['average_price']:,.0f}"
        if summary["average_price"] is not None else "N/A"
    )

    c4.metric(
        "Median Sale Price",
        f"${summary['median_price']:,.0f}"
        if summary["median_price"] is not None else "N/A"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Dataset Split")

        split_df = pd.DataFrame(stats["by_split"])

        fig = px.pie(
            split_df,
            names="split_type",
            values="sample_count",
            hole=0.55,
            color="split_type",
            color_discrete_map={
                "train": "#1E40AF",
                "validation": "#60A5FA",
                "test": "#BFDBFE"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Bedroom Distribution")

        bedroom_df = pd.DataFrame(stats["by_bedrooms"])

        fig = px.bar(
            bedroom_df,
            x="bedrooms",
            y="sample_count",
            color_discrete_sequence=["#2563EB"],
            labels={
                "bedrooms": "Bedrooms",
                "sample_count": "Properties"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sale Price Distribution")

    price_df = pd.DataFrame(stats["price_distribution"])

    fig = px.bar(
        price_df,
        x="price_from",
        y="sample_count",
        color_discrete_sequence=["#3B82F6"],
        labels={
            "price_from": "Price Range Start (USD)",
            "sample_count": "Properties"
        }
    )

    fig.update_traces(width=90000)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average Price by ZIP Code")

    zip_df = pd.DataFrame(stats["by_zipcode"])

    fig = px.bar(
        zip_df.sort_values(
            "average_price",
            ascending=False
        ).head(15),
        x="zipcode",
        y="average_price",
        color_discrete_sequence=["#1D4ED8"],
        labels={
            "zipcode": "ZIP Code",
            "average_price": "Average Price (USD)"
        }
    )

    fig.update_xaxes(type="category")

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Property Explorer")

    c1, c2, c3 = st.columns(3)

    split = c1.selectbox(
        "Dataset Split",
        ["All", "train", "validation", "test"]
    )

    zipcode = c2.selectbox(
        "ZIP Code",
        ["All"] + zip_df["zipcode"].tolist()
    )

    limit = c3.selectbox(
        "Records per page",
        [10, 25, 50, 100],
        index=2
    )

    filters = {
        "split_type": None if split == "All" else split,
        "zipcode": None if zipcode == "All" else zipcode
    }

    result = get_dataset(
        limit=limit,
        offset=0,
        **filters
    )

    total = result["total"]

    max_page = max(1, (total + limit - 1) // limit)

    page = st.number_input(
        "Page",
        min_value=1,
        max_value=max_page,
        value=1
    )

    if page > 1:
        result = get_dataset(
            limit=limit,
            offset=(page - 1) * limit,
            **filters
        )

    st.caption(f"{total:,} matching records")

    st.dataframe(
        pd.DataFrame(result["records"]),
        use_container_width=True,
        hide_index=True
    )

except requests.RequestException:
    st.error("Could not retrieve dataset information.")