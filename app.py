import streamlit as st
import pandas as pd
import joblib

model = joblib.load("titanic_model.pkl")
st.title("🚢 Titanic Survival Prediction App")
st.write("Predict whether a passenger would survive based on details.")
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.slider("Age", 1, 80, 25)
sibsp = st.number_input("Siblings / Spouses", 0, 8, 0)
parch = st.number_input("Parents / Children", 0, 6, 0)
fare = st.number_input("Fare", 0.0, 600.0, 50.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])
sex = 1 if sex == "Male" else 0

embarked_map = {"S": 0, "C": 1, "Q": 2}
embarked = embarked_map[embarked]
input_data = pd.DataFrame([{
    "pclass": pclass,
    "sex": sex,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": fare,
    "embarked": embarked
}])
if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")
