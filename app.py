
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Attendance Analytics",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1120, #111c32);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #101a2d;
    border-right: 1px solid #26344d;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 700;
}

p, label {
    color: #cbd5e1 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172740, #1e3453);
    border: 1px solid #334b6b;
    padding: 22px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0891b2);
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background-color: #172740;
    border-color: #334b6b;
    border-radius: 8px;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)

# Load Model
model = joblib.load("models/attendance_model.pkl")
results = pd.read_csv("backtest_results.csv")

st.write("Backtest CSV Columns:")
st.write(results.columns.tolist())

st.write(results.head())

# Sidebar
st.sidebar.title("📊 Attendance AI")
st.sidebar.caption("Student Analytics Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Model Performance", "About"]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Machine Learning")

# Dashboard
if page == "Dashboard":

    st.title("Attendance Analytics")
    st.caption("Smart Student Attendance Prediction System")

    st.divider()

    st.subheader("🎯 Attendance Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        school_open = st.selectbox(
            "School Status",
            ["Yes", "No"]
        )

    with col2:
        day = st.selectbox(
            "Day of Week",
            [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ]
        )

    with col3:
        rainy_day = st.selectbox(
            "Weather Condition",
            ["Yes", "No"]
        )

    st.write("")

    if st.button("🚀 Predict Attendance"):

        school_value = school_open == "Yes"
        rainy_value = rainy_day == "Yes"

        input_data = pd.DataFrame({
            "School_Open": [school_value],
            "Day": [day],
            "Rainy_Day": [rainy_value]
        })

        prediction = model.predict(input_data)

        st.divider()

        st.subheader("📈 Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Predicted Attendance",
                f"{prediction[0]:.0f} Students"
            )

        with result_col2:
            st.metric(
                "School Status",
                "Open" if school_value else "Closed"
            )

        st.success("Attendance prediction generated successfully!")

# Model Performance
elif page == "Model Performance":

    st.title("Model Performance")
    st.caption("Machine Learning Model Evaluation")

    st.divider()

    st.info(
        "Weekly MAE, backtesting results and prediction charts "
        "will be displayed here."
    )

# About
elif page == "About":

    st.title("About Attendance Analytics")

    st.caption("An intelligent student attendance forecasting project.")

    st.divider()

    st.subheader("Project Overview")

    st.write(
        "This project predicts daily student attendance "
        "using historical attendance patterns and weather conditions."
    )

    st.subheader("Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.info("Python")

    with tech2:
        st.info("Scikit-learn")

    with tech3:
        st.info("Streamlit")

    st.subheader("Machine Learning Model")

    st.write("Random Forest Regressor")
