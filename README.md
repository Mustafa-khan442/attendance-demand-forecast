# Attendance Demand Forecasting

## 1. Project Overview

Attendance Demand Forecasting is a machine learning project designed to predict daily student attendance using historical attendance records.

Schools need to estimate daily student attendance to manage staff, classrooms, resources, and daily operations efficiently.

This project develops an attendance forecasting system using a Tuned Random Forest Regressor and provides an interactive Streamlit dashboard for making attendance predictions.

The project evaluates model performance through chronological train/test splitting and 8-week backtesting.

## 2. Client Problem

Schools need reliable attendance estimates to support daily planning and resource allocation.

The objective of this project is to predict student attendance based on historical patterns and relevant factors such as weekdays, school status, and rainy weather.

## 3. Dataset Description

The dataset is stored in `attendance_data.csv` and contains daily attendance records for 2026.

**Input Features:**
- `School_Open`: Indicates whether the school is open.
- `Day`: Day of the week.
- `Rainy_Day`: Indicates whether it is a rainy day.

**Target Variable:**
- `Attendance`: Number of students attending school.

## 4. Model Development

A Random Forest Regressor was selected for the attendance forecasting task.

The model was tuned using TimeSeriesSplit cross-validation to evaluate different hyperparameter configurations while preserving chronological order.

**Selected Model Parameters:**
- Model: Random Forest Regressor
- Number of Estimators: 100
- Maximum Depth: 3
- Random State: 42

The trained model is saved using Joblib.

**Model Location:**
`models/attendance_model.pkl`

## 5. Model Evaluation

The model was evaluated using chronological train/test splitting.

| Evaluation Metric | Result |
|---|---:|
| Baseline Model MAE | 14.56 |
| Tuned Model MAE | 4.60 |
| Improvement in MAE | 9.96 |
| Cross-Validation Average MAE | 5.44 |

### 8-Week Backtesting Results

The model was further evaluated using 8-week chronological backtesting.

| Week | MAE |
|---|---:|
| Week 1 | 6.45 |
| Week 2 | 3.29 |
| Week 3 | 5.87 |
| Week 4 | 8.19 |
| Week 5 | 6.52 |
| Week 6 | 10.32 |
| Week 7 | 7.16 |
| Week 8 | 6.73 |
| **Average Weekly MAE** | **6.82** |

The backtesting results are saved in `backtest_results.csv`.

A visualization of weekly backtesting performance is available in `backtest_mae.png`.

## 6. Streamlit Dashboard

The project includes an interactive Streamlit dashboard.

**Dashboard Features:**
- Select a forecast date.
- Select school status.
- Select rainy or non-rainy weather.
- Automatically determine the day of the week.
- Generate predicted student attendance.
- Display an estimated attendance range.
- View model performance and backtesting results.

The estimated range uses the latest available weekly backtesting MAE as an error-based approximation. It is not a statistical confidence interval.

**Live Dashboard:**

https://attendance-demand-forecasting-gfpemwtkyrxsitkkxkahnb.streamlit.app/

## 7. Model Card

| Item | Description |
|---|---|
| Model Name | Attendance