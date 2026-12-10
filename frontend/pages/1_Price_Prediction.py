import streamlit as st
from services.api_client import create_prediction

st.title("Price Prediction")
st.caption(
    "Educational demonstration based on historical "
    "King County sales data from 2014–2015. "
    "Not a current market valuation."
)
st.caption("Enter the property characteristics to estimate the sale price.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=8.0, value=2.5, step=0.5)
        sqft_living = st.number_input("Living Area (sqft)", min_value=1, max_value=13540, value=1800)
        sqft_lot = st.number_input("Lot Area (sqft)", min_value=1, max_value=1651359, value=5000)
        floors = st.number_input("Floors", min_value=1.0, max_value=3.5, value=2.0, step=0.5)
        waterfront = st.selectbox("Waterfront", options=[0, 1], index=0)

    with col2:
        view = st.slider("View", min_value=0, max_value=4, value=0)
        condition = st.slider("Condition", min_value=1, max_value=5, value=3)
        grade = st.slider("Grade", min_value=1, max_value=13, value=8)
        yr_built = st.number_input("Year Built", min_value=1900, max_value=2015, value=2005)
        zipcode = st.text_input("ZIP Code", value="98115")

    submitted = st.form_submit_button("Predict Price")

if submitted:
    payload = {
        "bedrooms": int(bedrooms),
        "bathrooms": float(bathrooms),
        "sqft_living": int(sqft_living),
        "sqft_lot": int(sqft_lot),
        "floors": float(floors),
        "waterfront": int(waterfront),
        "view": int(view),
        "condition": int(condition),
        "grade": int(grade),
        "yr_built": int(yr_built),
        "zipcode": zipcode
    }

    try:
        result = create_prediction(payload)

        st.success("Prediction created successfully.")

        st.metric(
            label="Estimated House Price",
            value=f"${result['predicted_price']:,.2f}"
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Model", result["model_name"])
        c2.metric("Version", result["model_version"])
        c3.metric("Inference Time (ms)", f"{result['inference_time_ms']:.2f}")

        st.write("**Inference ID:**", result["inference_id"])
        st.write("**Backend Instance:**", result["backend_instance"])
        st.write("**Created At:**", result["created_at"])

    except Exception as exc:
        st.error("Prediction failed.")