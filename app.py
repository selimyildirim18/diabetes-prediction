from __future__ import annotations
import sys
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Diabetes Prediction")
st.title("Diabetes Prediction")
st.write("Enter patient information to predict diabetes diagnosis.")

REPO_ID = "selimyildirim18/Predicting_Diabetes"
FILENAME = "model.pkl"

class diabetes_feature_engineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.d1 = {"no formal": 1, "highschool": 2, "graduate": 3, "postgraduate": 4}
        self.d2 = {"low": 1, "lower-middle": 2, "middle": 3, "upper-middle": 4, "high": 5}
        self.d3 = {"current": 1, "former": 2, "never": 3}
        self.d4 = {"unemployed": 1, "student": 2, "employed": 3, "retired": 4}

    @staticmethod
    def _norm(s: pd.Series) -> pd.Series:
        return s.astype(str).str.strip().str.lower()

    def fit(self, x: pd.DataFrame, y=None):
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        if "education_level" in x.columns:
            x["education_level"] = self._norm(x["education_level"]).map(self.d1)
        if "income_level" in x.columns:
            x["income_level"] = self._norm(x["income_level"]).map(self.d2)
        if "smoking_status" in x.columns:
            x["smoking_status"] = self._norm(x["smoking_status"]).map(self.d3)
        if "employment_status" in x.columns:
            x["employment_status"] = self._norm(x["employment_status"]).map(self.d4)
        return x

@st.cache_resource
def load_model():
    try:
        sys.modules["__main__"].diabetes_feature_engineer = diabetes_feature_engineer
        model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None

with st.spinner("Loading model..."):
    model = load_model()

if model is not None:
    st.subheader("Patient Features")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 1, 120, 45)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0, 0.1)
        whr = st.number_input("Waist to Hip Ratio", 0.5, 2.0, 0.9, 0.01)
        sbp = st.number_input("Systolic BP", 80, 200, 120)
        dbp = st.number_input("Diastolic BP", 50, 130, 80)
        hr = st.number_input("Heart Rate", 40, 200, 75)
        chol_tot = st.number_input("Total Cholesterol", 100, 400, 200)
        hdl = st.number_input("HDL Cholesterol", 20, 150, 55)

    with col2:
        ldl = st.number_input("LDL Cholesterol", 50, 300, 120)
        tg = st.number_input("Triglycerides", 50, 500, 150)
        alc_week = st.number_input("Alcohol Consumption/Week", 0.0, 50.0, 2.0, 0.5)
        pa_min_wk = st.number_input("Physical Activity (min/week)", 0, 1000, 150)
        diet = st.number_input("Diet Score", 0.0, 10.0, 5.0, 0.1)
        sleep_hrs = st.number_input("Sleep Hours/Day", 0.0, 24.0, 7.0, 0.5)
        screen_hrs = st.number_input("Screen Time Hours/Day", 0.0, 24.0, 4.0, 0.5)

    with col3:
        gender = st.selectbox("Gender", ["male", "female"])
        ethnicity = st.selectbox("Ethnicity", ["asian", "black", "hispanic", "white", "other"])
        edu_lvl = st.selectbox("Education Level", ["no formal", "highschool", "graduate", "postgraduate"])
        inc_lvl = st.selectbox("Income Level", ["low", "lower-middle", "middle", "upper-middle", "high"])
        smoke_stat = st.selectbox("Smoking Status", ["never", "former", "current"])
        emp_stat = st.selectbox("Employment Status", ["unemployed", "student", "employed", "retired"])
        fam_hist = st.selectbox("Family History Diabetes", [0, 1], format_func=lambda x: "Yes" if x else "No")
        htn_hist = st.selectbox("Hypertension History", [0, 1], format_func=lambda x: "Yes" if x else "No")
        cvd_hist = st.selectbox("Cardiovascular History", [0, 1], format_func=lambda x: "Yes" if x else "No")

    if st.button("Predict"):
        X = pd.DataFrame([{
            "age": age,
            "alcohol_consumption_per_week": alc_week,
            "physical_activity_minutes_per_week": pa_min_wk,
            "diet_score": diet,
            "sleep_hours_per_day": sleep_hrs,
            "screen_time_hours_per_day": screen_hrs,
            "bmi": bmi,
            "waist_to_hip_ratio": whr,
            "systolic_bp": sbp,
            "diastolic_bp": dbp,
            "heart_rate": hr,
            "cholesterol_total": chol_tot,
            "hdl_cholesterol": hdl,
            "ldl_cholesterol": ldl,
            "triglycerides": tg,
            "gender": gender.capitalize(),
            "ethnicity": ethnicity.capitalize(),
            "education_level": edu_lvl,
            "income_level": inc_lvl,
            "smoking_status": smoke_stat,
            "employment_status": emp_stat,
            "family_history_diabetes": fam_hist,
            "hypertension_history": htn_hist,
            "cardiovascular_history": cvd_hist,
        }])

        proba = float(model.predict_proba(X)[:, 1][0])
        pred = int(proba >= 0.5)

        st.divider()
        st.subheader("Prediction Result")
        if pred == 1:
            st.error(f"Diabetes Detected")
        else:
            st.success(f"No Diabetes")

        col1, col2 = st.columns(2)
        col1.metric("Prediction", "Yes" if pred == 1 else "No")
        col2.metric("Probability", f"{proba*100:.2f}%")
