import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Wildfire Risk Prediction", page_icon="🔥", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("wildfire_model.pkl")

model = load_model()

st.title("🔥 Wildfire Risk Prediction and Early Response System")
st.write("Enter environmental conditions below to predict wildfire risk.")

with st.form("prediction_form"):
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=35.0)
    rh = st.number_input("Relative Humidity (RH)", min_value=0.0, max_value=100.0, value=30.0)
    ws = st.number_input("Wind Speed (Ws)", min_value=0.0, max_value=100.0, value=20.0)
    rain = st.number_input("Rain", min_value=0.0, max_value=50.0, value=0.0)
    ffmc = st.number_input("FFMC", min_value=0.0, max_value=100.0, value=85.0)
    dmc = st.number_input("DMC", min_value=0.0, max_value=300.0, value=20.0)
    dc = st.number_input("DC", min_value=0.0, max_value=1000.0, value=100.0)
    isi = st.number_input("ISI", min_value=0.0, max_value=100.0, value=10.0)
    bui = st.number_input("BUI", min_value=0.0, max_value=500.0, value=25.0)
    fwi = st.number_input("FWI", min_value=0.0, max_value=100.0, value=15.0)

    submit = st.form_submit_button("Predict Wildfire Risk")

if submit:
    temp_humidity_ratio = temperature / (rh + 1)
    wind_dryness = ws * temp_humidity_ratio
    rain_inverse = 1 / (rain + 1)

    sample_input = pd.DataFrame([{
        "Temperature": temperature,
        "RH": rh,
        "Ws": ws,
        "Rain": rain,
        "FFMC": ffmc,
        "DMC": dmc,
        "DC": dc,
        "ISI": isi,
        "BUI": bui,
        "FWI": fwi,
        "temp_humidity_ratio": temp_humidity_ratio,
        "wind_dryness": wind_dryness,
        "rain_inverse": rain_inverse
    }])

    prediction = model.predict(sample_input)[0]

    probability = None
    if hasattr(model.named_steps["model"], "predict_proba"):
        probability = model.predict_proba(sample_input)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🔥 High Wildfire Risk / Fire Likely")
    else:
        st.success("✅ Low Wildfire Risk / Not Fire")

    if probability is not None:
        st.write(f"**Probability of Fire:** {probability:.2f}")

        if probability >= 0.67:
            st.warning("Suggested response: Trigger high alert and immediate monitoring.")
        elif probability >= 0.34:
            st.info("Suggested response: Increase patrols and observation frequency.")
        else:
            st.write("Suggested response: Continue routine monitoring.")

    st.subheader("Input Summary")
    st.dataframe(sample_input)