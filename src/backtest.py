import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error

print("Backtesting started...")
df = pd.read_csv("attendance_data.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

print("Total rows:", len(df))
print("Start date:", df["Date"].min())
print("End date:", df["Date"].max())
test_start = df["Date"].max() - pd.Timedelta(weeks=8)

test_df = df[df["Date"] > test_start].copy()

print("Backtest start:", test_df["Date"].min())
print("Backtest end:", test_df["Date"].max())
print("Backtest rows:", len(test_df))
features = ["School_Open", "Day", "Rainy_Day"]

X_test = test_df[features]
y_test = test_df["Attendance"]

model = joblib.load("models/attendance_model.pkl")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print("8-Week Backtest MAE:", round(mae, 2))
print("Test rows:", len(y_test))