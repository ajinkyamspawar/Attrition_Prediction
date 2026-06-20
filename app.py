import streamlit as st
import pandas as pd
import joblib

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")

# =========================================================
# LOAD MODEL + FEATURE LIST
# =========================================================
model = joblib.load("attrition_top14_lr_model.pkl")
final_features = joblib.load("top14_feature_names.pkl")

# =========================================================
# TITLE
# =========================================================
st.title("Employee Attrition Prediction")
st.write("Predict whether an employee is likely to leave the company.")

st.markdown("---")

# =========================================================
# INPUTS
# =========================================================
st.subheader("Enter Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    EnvironmentSatisfaction = st.selectbox(
        "Environment Satisfaction", [1, 2, 3, 4], index=2
    )
    JobInvolvement = st.selectbox(
        "Job Involvement", [1, 2, 3, 4], index=2
    )
    JobLevel = st.selectbox(
        "Job Level", [1, 2, 3, 4, 5], index=0
    )
    NumCompaniesWorked = st.number_input(
        "Number of Companies Worked", min_value=0, max_value=20, value=2
    )
    PercentSalaryHike = st.number_input(
        "Percent Salary Hike", min_value=0, max_value=100, value=15
    )
    PerformanceRating = st.selectbox(
        "Performance Rating", [1, 2, 3, 4], index=2
    )

with col2:
    StockOptionLevel = st.selectbox(
        "Stock Option Level", [0, 1, 2, 3], index=0
    )
    TotalWorkingYears = st.number_input(
        "Total Working Years", min_value=0, max_value=50, value=5
    )
    YearsAtCompany = st.number_input(
        "Years At Company", min_value=0, max_value=40, value=3
    )
    YearsInCurrentRole = st.number_input(
        "Years In Current Role", min_value=0, max_value=30, value=2
    )
    YearsSinceLastPromotion = st.number_input(
        "Years Since Last Promotion", min_value=0, max_value=30, value=1
    )
    DistanceFromHome = st.number_input(
        "Distance From Home", min_value=0, max_value=100, value=5
    )

with col3:
    OverTime = st.selectbox(
        "OverTime", ["No", "Yes"], index=0
    )
    JobSatisfaction = st.selectbox(
        "Job Satisfaction", [1, 2, 3, 4], index=2
    )
    RelationshipSatisfaction = st.selectbox(
        "Relationship Satisfaction", [1, 2, 3, 4], index=2
    )
    WorkLifeBalance = st.selectbox(
        "Work Life Balance", [1, 2, 3, 4], index=2
    )

st.markdown("---")

# =========================================================
# PREDICT BUTTON
# =========================================================
if st.button("Predict Attrition"):

    # -----------------------------------------------------
    # ENGINEER FINAL FEATURES
    # -----------------------------------------------------
    RoleStagnationRatio = YearsInCurrentRole / (YearsAtCompany + 1)
    TotalSatisfaction = (
        EnvironmentSatisfaction
        + JobSatisfaction
        + RelationshipSatisfaction
        + WorkLifeBalance
    )
    AvgYearsPerCompany = TotalWorkingYears / (NumCompaniesWorked + 1)
    DistanceOverTime = DistanceFromHome * (1 if OverTime == "Yes" else 0)

    # -----------------------------------------------------
    # BUILD INPUT DATAFRAME EXACTLY AS TRAINING FEATURES
    # -----------------------------------------------------
    input_data = pd.DataFrame([{
        "EnvironmentSatisfaction": EnvironmentSatisfaction,
        "JobInvolvement": JobInvolvement,
        "JobLevel": JobLevel,
        "NumCompaniesWorked": NumCompaniesWorked,
        "PercentSalaryHike": PercentSalaryHike,
        "PerformanceRating": PerformanceRating,
        "StockOptionLevel": StockOptionLevel,
        "TotalWorkingYears": TotalWorkingYears,
        "YearsInCurrentRole": YearsInCurrentRole,
        "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "RoleStagnationRatio": RoleStagnationRatio,
        "TotalSatisfaction": TotalSatisfaction,
        "AvgYearsPerCompany": AvgYearsPerCompany,
        "DistanceOverTime": DistanceOverTime
    }])

    # reorder according to saved training feature order
    input_data = input_data[final_features]

    # -----------------------------------------------------
    # PREDICT
    # -----------------------------------------------------
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # -----------------------------------------------------
    # SHOW RESULT
    # -----------------------------------------------------
    st.subheader("Prediction Result")
    st.write(f"### Attrition Probability: **{probability:.2%}**")

    if prediction == 1:
        st.error("Prediction: Employee is likely to leave the company.")
    else:
        st.success("Prediction: Employee is likely to stay with the company.")

    # optional interpretation
    if probability >= 0.70:
        st.warning("Risk Level: High attrition risk")
    elif probability >= 0.40:
        st.info("Risk Level: Moderate attrition risk")
    else:
        st.success("Risk Level: Low attrition risk")