# Attendance Demand Forecasting

## 1. Client Problem

Schools need to estimate daily student attendance to manage staff, classrooms, resources, and daily operations efficiently.

This project develops an attendance forecasting system that predicts student attendance using historical attendance records and relevant features such as weekdays, school status, and rainy days.

The objective is to evaluate how accurately machine learning models can predict future attendance.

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
├── attendance_model.pkl
├── README.md
│
└── src/
    ├── generate_data.py
    ├── baseline.py
    └── tuned_model.py
```

## 4. How to Run the Project

### Requirements

- Python 3
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

### Generate Dataset

```bash
python src/generate_data.py
```

### Run Baseline Model

```bash
python src/baseline.py
```

### Run Tuned Model

```bash
python src/tuned_model.py
```

The baseline model calculates weekday-wise average attendance, while the tuned Random Forest model uses selected features and hyperparameter tuning to improve predictions.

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

The models are evaluated using Mean Absolute Error (MAE).

**Baseline MAE: 14.56 students**

**Tuned Random Forest MAE: 4.60 students**

### Model Comparison

| Model | Test MAE |
|---|---:|
| Baseline Model | 14.56 |
| Tuned Random Forest | 4.60 |
| Improvement | 9.96 |

A lower MAE indicates better prediction performance.

### Hyperparameter Tuning

Three different `max_depth` values were tested using 5-fold TimeSeriesSplit cross-validation.

| Max Depth | Average CV MAE |
|---|---:|
| 3 | 5.44 |
| 5 | 5.58 |
| 7 | 5.58 |

The best configuration was selected based on the lowest average cross-validation MAE.

## 8. Future Improvements

- Add more historical attendance data.
- Include additional weather and holiday information.
- Explore other machine learning algorithms.
- Improve prediction accuracy through further experimentation.

## 9. Conclusion

The Tuned Random Forest model outperformed the Baseline Model, achieving a test MAE of 4.60 compared to 14.56 for the baseline model. This represents an improvement of 9.96 MAE points.

The tuned model performed better because it learned attendance patterns using multiple features, including school status, weekdays, and rainy days.

The 5-fold TimeSeriesSplit cross-validation results showed variation across folds. The MAE was approximately 8.87 in Fold 1, 7.89 in Fold 2, 1.74 in Fold 3, 2.42 in Fold 4, and 6.98 in Fold 5. This indicates that model performance varied across different time periods rather than remaining consistent.

The average cross-validation MAE for the selected configuration was 5.44. The best-performing configuration used `n_estimators=100`, `max_depth=3`, and `random_state=42`.

The trained model was saved using Joblib for future predictions.