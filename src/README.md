# Attendance Demand Forecasting

## 1. Client Problem

Schools need to estimate daily student attendance to manage staff, classrooms, resources, and daily operations efficiently.

This project develops a baseline forecasting system that predicts student attendance using historical attendance records and weekday patterns.

The objective is to evaluate how accurately historical weekday averages can predict future attendance.

## 2. Dataset Description

The dataset is stored in `attendance_data.csv` and contains daily attendance records for 2026.

It includes the following columns:

| Column | Description |
|---|---|
| Date | Date of the attendance record |
| Day | Day of the week |
| Is_Weekend | Indicates whether the day is a weekend |
| Is_Holiday | Indicates whether the day is a public holiday |
| School_Open | Indicates whether the school is open |
| Rainy_Day | Indicates whether it was a rainy day |
| Attendance | Actual number of students attending |
| Expected_Attendance | Expected attendance on an open school day |

## 3. Project Structure

```text
attendance-demand-forecast/
│
├── attendance_data.csv
├── README.md
│
└── src/
    ├── generate_data.py
    └── baseline.py
```

## 4. How to Run the Project

### Requirements

- Python 3
- Pandas
- NumPy

Install dependencies:

```bash
pip install pandas numpy
```

### Generate Dataset

```bash
python src/generate_data.py
```

### Run Baseline Model

```bash
python src/baseline.py
```

The script calculates weekday-wise average attendance, predicts attendance for test dates, and evaluates the predictions using Mean Absolute Error (MAE).

## 5. Train/Test Split

The dataset is divided chronologically:

- Training data: January 1 – September 30, 2026
- Testing data: October 1 – December 31, 2026

A date-based split is used because the project focuses on forecasting future attendance using historical records.

Random splitting could mix future records into the training dataset, resulting in data leakage and an unrealistic evaluation.

## 6. Baseline Model

The baseline model calculates the average attendance for each weekday using the training dataset.

For every test date, it predicts attendance using the average attendance of the corresponding weekday.

## 7. Model Evaluation

The model is evaluated using Mean Absolute Error (MAE).

**Baseline MAE: 14.56 students**

This means the predictions differ from actual attendance by an average of approximately 14.56 students per test day.

## 8. Future Improvements

- Add machine learning forecasting models.
- Include weather and holiday information.
- Compare model performance using MAE.
- Improve prediction accuracy.
