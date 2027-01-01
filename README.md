
# Attendance Demand Forecasting

## 1. Project Overview

Attendance Demand Forecasting is a machine learning project designed to predict daily student attendance using historical attendance records.

Schools need to estimate daily student attendance to manage staff, classrooms, resources, and daily operations efficiently.

This project develops an attendance forecasting system using a Tuned Random Forest Regressor and provides an interactive Streamlit dashboard for making attendance predictions.

The project evaluates model performance through chronological train/test evaluation, time-series cross-validation, and 8-week backtesting.

## 2. Client Problem

Schools need reliable attendance estimates to support:

- Staff planning
- Classroom allocation
- Resource management
- Daily operational decisions

The objective is to develop a machine learning model that predicts student attendance based on historical attendance patterns, weekdays, school status, and rainy days.

## 3. Dataset Description

The dataset is stored in `attendance_data.csv` and contains daily attendance records for 2026.

### Dataset Columns

| Column | Description |
|---|---|
| Date | Date of the attendance record |
| Day | Day of the week |
| Is_Weekend | Indicates whether the day is a weekend |
| Is_Holiday | Indicates whether the day is a public holiday |
| School_Open | Indicates whether the school is open |
| Rainy_Day | Indicates whether it was a rainy day |
| Term_Flag | Indicates whether the date falls within an academic term |
| Attendance | Actual number of students attending |
| Expected_Attendance | Expected attendance on an open school day |

### Model Features

The prediction model uses the following input features:

- `School_Open`
- `Day`
- `Rainy_Day`

**Target Variable:** `Attendance`

## 4. Project Structure

```text
attendance-demand-forecast/
│
├── attendance_data.csv
├── models/attendance_model.pkl
├── backtest_results.csv
├── app.py
├── README.md
│
└── src/
    ├── generate_data.py
    ├── baseline.py
    ├── tuned_model.py
    └── backtest.py
```

## 5. Technologies and Installation

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Git and GitHub

### Requirements

- Python 3
- Required Python libraries

### Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

### Generate Dataset

```bash
py src/generate_data.py
```

This generates the daily attendance dataset for 2026.

## 6. Model Development

### Baseline Model

The baseline model calculates the average attendance for each weekday using the training dataset.

For every test date, it predicts attendance using the average attendance of the corresponding weekday.

Run the baseline model:

```bash
py src/baseline.py
```

### Tuned Random Forest Model

A Random Forest Regressor was developed and optimized using hyperparameter tuning.

The model uses selected attendance-related features to predict daily student attendance.

Run the tuned model:

```bash
py src/tuned_model.py
```

### Train/Test Split

The dataset is divided chronologically:

- Training data: January 1 – September 30, 2026
- Testing data: October 1 – December 31, 2026

A date-based split is used because the project focuses on forecasting future attendance using historical records.

Random splitting could mix future records into the training dataset, resulting in data leakage and an unrealistic evaluation.

### Hyperparameter Tuning

Three different `max_depth` values were tested using 5-fold TimeSeriesSplit cross-validation.

| Max Depth | Average CV MAE |
|---|---:|
| 3 | 5.44 |
| 5 | 5.58 |
| 7 | 5.58 |

The best configuration was selected based on the lowest average cross-validation MAE.

**Selected Configuration:**

- `n_estimators=100`
- `max_depth=3`
- `random_state=42`

## 7. Model Evaluation

The models are evaluated using Mean Absolute Error (MAE).

MAE measures the average absolute difference between actual and predicted attendance.

### Model Comparison

| Model | Test MAE |
|---|---:|
| Baseline Model | 14.56 |
| Tuned Random Forest | 4.60 |
| Improvement | 9.96 |

The Tuned Random Forest model achieved a lower MAE than the baseline model.

A lower MAE indicates better prediction performance.

### Cross-Validation Results

The 5-fold TimeSeriesSplit cross-validation results were:

| Fold | MAE |
|---|---:|
| Fold 1 | 8.87 |
| Fold 2 | 7.89 |
| Fold 3 | 1.74 |
| Fold 4 | 2.42 |
| Fold 5 | 6.98 |

**Average Cross-Validation MAE: 5.44**

These results indicate that model performance varied across different time periods.

## 8. 8-Week Backtesting

An 8-week backtesting process was implemented to evaluate model performance across multiple time periods.

Instead of evaluating the model on only one test period, the backtesting process evaluates weekly prediction errors using Mean Absolute Error.

### Backtesting Method

1. Divide the evaluation period into weekly sections.
2. Train the model using records available before each evaluation week.
3. Generate attendance predictions for the evaluation week.
4. Calculate weekly Mean Absolute Error.
5. Repeat the process across eight weeks.

### Backtesting Results

| Week | MAE |
|---:|---:|
| 1 | 6.45 |
| 2 | 3.29 |
| 3 | 5.87 |
| 4 | 8.19 |
| 5 | 6.52 |
| 6 | 10.32 |
| 7 | 7.16 |
| 8 | 6.73 |

**Average Weekly MAE: 6.82 students**

**Best Weekly MAE: 3.29 students (Week 2)**

The results are saved in:

`backtest_results.csv`

Run backtesting:

```bash
py src/backtest.py
```

## 9. Model Card and Limitations

### Model Information

| Item | Description |
|---|---|
| Model Name | Attendance Demand Forecasting Model |
| Model Type | Random Forest Regressor |
| Prediction Task | Daily student attendance forecasting |
| Target Variable | Attendance |
| Input Features | School_Open, Day, Rainy_Day |
| Dataset | Daily attendance records for 2026 |
| Model File | `models/attendance_model.pkl` |
| Model Serialization | Joblib |

### Intended Use

The model is designed to estimate daily student attendance and support school resource planning.

Potential applications include:

- Staff planning
- Classroom management
- Daily resource allocation
- Attendance estimation

### Model Performance

The Tuned Random Forest model achieved a test MAE of 4.60 students on the original chronological test split.

The baseline model achieved a test MAE of 14.56 students.

The separate 8-week backtesting evaluation achieved an average weekly MAE of 6.82 students.

### Limitations

- The dataset covers only one year.
- Predictions depend on the quality of historical attendance data.
- Unexpected events may affect actual attendance.
- Weather information is represented only by a rainy-day indicator.
- The model may perform differently when applied to other schools.
- Predictions are estimates and are not guaranteed attendance figures.

## 10. Streamlit Dashboard

An interactive Streamlit web application was developed to make attendance predictions accessible through a user-friendly interface.

### Dashboard Pages

**Dashboard**

Users can select:

- Forecast date
- School Open status
- Rainy Day status

The application automatically determines the weekday from the selected date and generates an attendance prediction using the trained Random Forest model.

The dashboard displays:

- Predicted Attendance
- Estimated Attendance Range

The estimated range is calculated using the average weekly backtesting MAE:

Predicted Attendance ± Average Weekly MAE

This range is an MAE-based estimate and is not a statistical confidence interval.

**Model Performance**

Displays:

- Average Weekly MAE
- Weekly Backtesting Results

**About**

Provides an overview of the project, its objectives, and technologies used.

### Run Streamlit Application

```bash
py -m streamlit run app.py
```

The dashboard will open in the browser.

## 11. Handover Instructions

Follow these steps to run the project on another computer.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Mustafa-khan442/attendance-demand-forecast.git
```

### Step 2: Open the Project Directory

```bash
cd attendance-demand-forecast
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

### Step 4: Verify Required Files

Ensure the following files are available:

- `attendance_data.csv`
- `models/attendance_model.pkl`
- `app.py`
- `backtest_results.csv`

### Step 5: Launch Dashboard

```bash
py -m streamlit run app.py
```

### Step 6: Run Backtesting

```bash
py src/backtest.py
```

The backtesting results will be saved in `backtest_results.csv`.

### Model File Location

The trained model is loaded from the project root directory:

`models/attendance_model.pkl`

## 12. Conclusion and Future Improvements

### Conclusion

The Tuned Random Forest model outperformed the Baseline Model, achieving a test MAE of 4.60 compared to 14.56 for the baseline model.

This represents an improvement of 9.96 MAE points.

The model uses school status, weekdays, and rainy-day information to estimate daily student attendance.

The project also includes 5-fold TimeSeriesSplit cross-validation and an 8-week backtesting process to evaluate performance across different time periods.

An interactive Streamlit dashboard was developed to make attendance predictions and model performance analysis accessible through a web interface.

The dashboard also provides an estimated attendance range based on average weekly backtesting MAE.

The trained model is saved using Joblib and can be loaded for future predictions.

### Future Improvements

- Add more historical attendance data.
- Include additional weather information.
- Integrate more detailed holiday calendars.
- Explore other machine learning algorithms.
- Improve prediction accuracy through further experimentation.
- Evaluate performance using data from additional academic years.
- Deploy the dashboard online using Streamlit Community Cloud.
