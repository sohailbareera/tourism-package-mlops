import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧘")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Wellness Tourism Package - Purchase Predictor")
st.write(
    "Enter the customer's details to estimate how likely they are to buy the "
    "**Wellness Tourism Package**."
)

st.subheader("Customer details")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 80, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    income = st.number_input("Monthly income", 1000, 200000, 22000, step=500)
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
with c2:
    persons = st.number_input("Number of people visiting", 1, 10, 3)
    children = st.number_input("Children (under 5) visiting", 0, 5, 0)
    trips = st.number_input("Average trips per year", 0, 30, 3)
    star = st.selectbox("Preferred property star rating", [3.0, 4.0, 5.0])

st.subheader("Sales interaction")
c3, c4 = st.columns(2)
with c3:
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = st.selectbox(
        "Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )
    duration = st.number_input("Duration of pitch (minutes)", 1, 130, 15)
with c4:
    followups = st.number_input("Number of follow-ups", 0, 10, 4)
    satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# Collect the inputs into a dataframe with the same columns used in training
input_df = pd.DataFrame(
    [{
        "Age": age,
        "TypeofContact": contact,
        "CityTier": city_tier,
        "DurationOfPitch": duration,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": persons,
        "NumberOfFollowups": followups,
        "ProductPitched": product,
        "PreferredPropertyStar": star,
        "MaritalStatus": marital,
        "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": satisfaction,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children,
        "MonthlyIncome": income,
    }]
)

with st.expander("Show the input dataframe"):
    st.dataframe(input_df)

if st.button("Predict", type="primary"):
    proba = model.predict_proba(input_df)[0, 1]
    pred = int(proba >= 0.5)
    st.metric("Probability of purchase", f"{proba:.1%}")
    if pred == 1:
        st.success("Likely to purchase - prioritise this customer for the campaign.")
    else:
        st.warning("Unlikely to purchase - a lower-priority lead for this package.")
