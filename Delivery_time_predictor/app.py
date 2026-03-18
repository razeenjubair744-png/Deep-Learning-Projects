import streamlit as st
import torch
import pandas as pd
import requests
import uvicorn
import threading
from fastapi import FastAPI
from pydantic import BaseModel
from helper_utils import DeliveryModel, rush_hour_feature, load_trained_assets

# 1. Load Assets & Sample Data
model, scaler = load_trained_assets()

# Function to create a small dummy dataset for the demo
def get_sample_data():
    return pd.DataFrame({
        'Distance (mi)': [2.5, 15.2, 5.0, 10.8, 3.2],
        'Hour (24h)': [12.0, 18.5, 8.5, 14.0, 17.0],
        'Weekend': [0, 0, 1, 0, 1],
        'Actual Time (min)': [15.2, 45.8, 22.1, 31.5, 19.4]
    })

# 2. FastAPI Backend (as previously defined)
app = FastAPI()
class DeliveryRequest(BaseModel):
    distance: float; hour: float; is_weekend: int

@app.post("/predict")
def predict_endpoint(req: DeliveryRequest):
    scaled_cont = scaler.transform([[req.distance, req.hour]])
    rush = rush_hour_feature(torch.tensor([req.hour]), torch.tensor([float(req.is_weekend)]))
    X = torch.tensor([[scaled_cont[0][0], scaled_cont[0][1], req.is_weekend, rush.item()]], dtype=torch.float32)
    with torch.no_grad():
        return {"prediction": round(model(X).item(), 2)}

# 3. Streamlit Frontend with Dataset Demo
def main():
    st.set_page_config(layout="wide", page_title="Delivery AI")
    st.title("📦 Delivery Intelligence Dashboard")

    # Create two columns: Left for Input/Results, Right for Data Demo
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Interactive Predictor")
        dist = st.number_input("Distance (miles)", 0.1, 20.0, 5.0)
        hour = st.slider("Time of Day (24h)", 8, 20, 12)
        wknd = st.toggle("Weekend Delivery")

        if st.button("Calculate ETA"):
            payload = {"distance": dist, "hour": float(hour), "is_weekend": int(wknd)}
            res = requests.post("http://127.0.0.1:8000/predict", json=payload).json()
            st.metric("Estimated Delivery Time", f"{res['prediction']} Minutes")

    with col2:
        st.subheader("Training Data Preview")
        st.write("This table shows examples of the data the model was trained on:")
        
        # Display the sample dataframe
        sample_df = get_sample_data()
        st.dataframe(sample_df, use_container_width=True, hide_index=True)
        
        st.info("""
        **How to read this:**
        - **Distance & Hour**: These are scaled automatically before the model sees them.
        - **Weekend**: Binary (1 for Yes, 0 for No).
        - **Rush Hour**: Calculated internally if the time is between 7-9 or 16-18 on a weekday.
        """)

if __name__ == "__main__":
    threading.Thread(target=lambda: uvicorn.run(app, port=8000), daemon=True).start()
    main()