import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "crop_yield_model.joblib"

@st.cache_resource
def load_package():
    return joblib.load(MODEL_PATH)

try:
    package = load_package()
    model = package["model"]
    features = package["features"]
    ranges = package["training_ranges"]
    metrics = package["metrics"]
except Exception as exc:
    st.error("Could not load the trained model. Check that crop_yield_model.joblib is in the same folder as app.py.")
    st.exception(exc)
    st.stop()

st.title("🌾 Crop Yield Prediction")
st.write("Estimate crop yield using the Multiple Linear Regression model trained in the notebook.")
st.caption("Predictions are estimates based on the training dataset, not guaranteed agricultural advice.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a page", ["Predict Yield", "Model Performance", "Batch Prediction", "About"])

if page == "Predict Yield":
    st.subheader("Enter farm conditions")
    with st.form("single_prediction"):
        cols = st.columns(2)
        values = {}
        for i, feature in enumerate(features):
            low = float(ranges[feature]["min"])
            high = float(ranges[feature]["max"])
            # Allow values outside the training range but warn the user.
            default = (low + high) / 2
            with cols[i % 2]:
                values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=float(max(0.0, default)),
                    step=0.1,
                    format="%.2f",
                    help=f"Training data range: {low:.2f} to {high:.2f}"
                )
        submitted = st.form_submit_button("Predict crop yield", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([values], columns=features)
        outside = [f for f in features if not ranges[f]["min"] <= values[f] <= ranges[f]["max"]]
        prediction = float(model.predict(input_df)[0])
        st.success("Prediction completed")
        st.metric("Estimated crop yield", f"{prediction:,.2f}")
        if outside:
            st.warning("These inputs are outside the training data range: " + ", ".join(outside) + ". Treat this estimate with extra caution.")
        result = input_df.copy()
        result["predicted_crop_yield"] = prediction
        st.dataframe(result, use_container_width=True)
        st.download_button(
            "Download prediction as CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="crop_yield_prediction.csv",
            mime="text/csv"
        )

elif page == "Model Performance":
    st.subheader("Test-set performance from the notebook")
    a, b, c, d = st.columns(4)
    a.metric("MAE", f"{metrics['MAE']:.3f}")
    b.metric("MSE", f"{metrics['MSE']:.3f}")
    c.metric("RMSE", f"{metrics['RMSE']:.3f}")
    d.metric("R² score", f"{metrics['R2']:.3f}")
    st.caption("These metrics are copied from the notebook's held-out test set. R² can be negative if the model performs worse than predicting the test-set mean.")

elif page == "Batch Prediction":
    st.subheader("Upload a CSV file")
    st.write("Your CSV must contain these columns: " + ", ".join(features))
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            missing = [f for f in features if f not in batch.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                inputs = batch[features].copy()
                for feature in features:
                    inputs[feature] = pd.to_numeric(inputs[feature], errors="coerce")
                if inputs.isnull().any().any():
                    st.error("Some required feature values are blank or non-numeric. Correct the CSV and upload it again.")
                else:
                    batch["predicted_crop_yield"] = model.predict(inputs)
                    st.success(f"Predicted yield for {len(batch)} records.")
                    st.dataframe(batch, use_container_width=True)
                    st.download_button(
                        "Download batch predictions",
                        data=batch.to_csv(index=False).encode("utf-8"),
                        file_name="crop_yield_batch_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as exc:
            st.error(f"Could not process the CSV: {exc}")

else:
    st.subheader("About this project")
    st.write("This application uses Multiple Linear Regression to estimate crop yield from the same five input features used in the uploaded notebook.")
    st.write("Model inputs:")
    for feature in features:
        st.write(f"- {feature.replace('_', ' ').title()}")
    st.info("The notebook uses rainfall, soil quality index, farm size, sunlight hours and fertilizer quantity. The target's unit is whatever unit is recorded in the source dataset.")
