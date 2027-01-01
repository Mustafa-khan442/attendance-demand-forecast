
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


# Load Model and Backtest Results
model = joblib.load("models/attendance_model.pkl")
results = pd.read_csv("backtest_results.csv")

# Average Weekly MAE

latest_week_mae = results["MAE"].iloc[-1]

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

    selected_date = st.date_input("Select Forecast Date")

    col1, col2 = st.columns(2)

    with col1:
        school_open = st.selectbox(
            "School Status",
            ["Yes", "No"]
        )
        school_open = school_open == "Yes"

    with col2:
        rainy_day = st.selectbox(
            "Weather Condition",
            ["Yes", "No"]
        )
        rainy_day = rainy_day == "Yes"

    day = selected_date.strftime("%A")

    st.write("")
    st.caption(f"Selected day: {day}")

    if st.button("Predict Attendance"):

        input_data = pd.DataFrame({
            "School_Open": [school_open],
            "Day": [day],
            "Rainy_Day": [rainy_day]
        })

        prediction = model.predict(input_data)[0]

        lower_range = max(0, prediction - latest_week_mae)
        upper_range = prediction + latest_week_mae

        st.divider()

        st.subheader("📈 Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Predicted Attendance",
                f"{prediction:.0f} Students"
            )

        with result_col2:
            st.metric(
                "Estimated Range",
                f"{lower_range:.0f} – {upper_range:.0f}"
            )

        st.success("Attendance prediction generated successfully!")

        st.caption(
            f"Estimated range is based on average weekly backtest "
            f"MAE of ±{latest_week_mae:.2f} students. "
            "This is an estimate, not a statistical confidence interval."
        )


# Model Performance
elif page == "Model Performance":

    st.title("Model Performance")
    st.caption("Machine Learning Model Evaluation")

    st.divider()

    st.metric(
        "Average Weekly Backtest MAE",
        f"{latest_week_mae:.2f}"
    )

    st.subheader("Weekly Backtesting Results")

    st.dataframe(
        results,
        use_container_width=True
    )


# About
elif page == "About":

    st.title("About Attendance Analytics")

    st.caption(
        "An intelligent student attendance forecasting project."
    )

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
