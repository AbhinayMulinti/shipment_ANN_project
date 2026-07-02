import pickle

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Will My Shipment Arrive On Time?",
    page_icon="📦",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Load artifacts (cached so they only load once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model.keras")
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("threshold.pkl", "rb") as f:
        threshold = pickle.load(f)
    return model, preprocessor, threshold


model, preprocessor, threshold = load_artifacts()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📦 Shipment On-Time Delivery Predictor")
st.write(
    "Enter the shipment details below and the model will predict whether "
    "the order is likely to reach the customer **on time**."
)

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------
with st.form("shipment_form"):
    col1, col2 = st.columns(2)

    with col1:
        warehouse_block = st.selectbox("Warehouse Block", ["A", "B", "C", "D", "F"])
        mode_of_shipment = st.selectbox("Mode of Shipment", ["Flight", "Road", "Ship"])
        product_importance = st.selectbox("Product Importance", ["low", "medium", "high"])
        gender = st.selectbox("Customer Gender", ["F", "M"])
        customer_care_calls = st.slider("Customer Care Calls", 2, 7, 4)
        customer_rating = st.slider("Customer Rating", 1, 5, 3)

    with col2:
        cost_of_product = st.number_input(
            "Cost of the Product ($)", min_value=1, max_value=1000, value=210
        )
        prior_purchases = st.slider("Prior Purchases", 2, 10, 4)
        discount_offered = st.number_input(
            "Discount Offered ($)", min_value=0, max_value=100, value=13
        )
        weight_in_gms = st.number_input(
            "Weight (grams)", min_value=1, max_value=10000, value=3600
        )

    submitted = st.form_submit_button("Predict")

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if submitted:
    # Recreate the same engineered features used during training
    discount_pct = discount_offered / cost_of_product
    cost_per_gram = cost_of_product / weight_in_gms

    input_df = pd.DataFrame(
        [
            {
                "Warehouse_block": warehouse_block,
                "Mode_of_Shipment": mode_of_shipment,
                "Customer_care_calls": customer_care_calls,
                "Customer_rating": customer_rating,
                "Cost_of_the_Product": cost_of_product,
                "Prior_purchases": prior_purchases,
                "Product_importance": product_importance,
                "Gender": gender,
                "Discount_offered": discount_offered,
                "Weight_in_gms": weight_in_gms,
                "Discount_pct": discount_pct,
                "Cost_per_gram": cost_per_gram,
            }
        ]
    )

    X_input = preprocessor.transform(input_df)
    probability = float(model.predict(X_input, verbose=0).ravel()[0])
    prediction = int(probability > threshold)

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(f"✅ Likely to be **DELIVERED LATE** — probability {probability:.1%}")
    else:
        st.success(f"✅ Likely to arrive **ON TIME** — probability of lateness {probability:.1%}")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        f"Model output probability: {probability:.4f} · "
        f"Decision threshold: {threshold:.2f} "
        "(1 = reached late, 0 = reached on time, per the original dataset encoding)"
    )

    with st.expander("See the exact features sent to the model"):
        st.dataframe(input_df.T.rename(columns={0: "value"}))

st.divider()
st.caption(
    "Model: Keras ANN tuned with Optuna · Preprocessing: scikit-learn ColumnTransformer "
    "(StandardScaler + OneHotEncoder) · Trained on the E-Commerce Shipping dataset."
)
