
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

print("Backtesting started...")

# Load dataset
df = pd.read_csv("attendance_data.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Last 8 weeks for testing
test_start = df["Date"].max() - pd.Timedelta(weeks=8)

test_df = df[df["Date"] > test_start].copy()

features = ["School_Open", "Day", "Rainy_Day"]

print("Total training dataset:", len(df) - len(test_df))
print("Total test rows:", len(test_df))
print("Test start:", test_df["Date"].min())
print("Test end:", test_df["Date"].max())

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("weekday", OneHotEncoder(handle_unknown="ignore"), ["Day"])
    ],
    remainder="passthrough"
)

# Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Store results
results = []
all_actuals = []
all_predictions = []

print("\nBacktesting started week by week...\n")

# Walk-forward backtesting
for week in range(8):

    week_start = test_df["Date"].min() + pd.Timedelta(weeks=week)

    week_end = week_start + pd.Timedelta(weeks=1)

    train = df[df["Date"] < week_start]

    weekly_test = df[
        (df["Date"] >= week_start) &
        (df["Date"] < week_end)
    ]

    X_train = train[features]
    y_train = train["Attendance"]

    X_test = weekly_test[features]
    y_test = weekly_test["Attendance"]

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict attendance
    predictions = pipeline.predict(X_test)

    # Calculate weekly MAE
    mae = mean_absolute_error(y_test, predictions)

    print("Week:", week + 1, "| MAE:", round(mae, 2))

    # Save weekly results
    results.append({
        "Week": week + 1,
        "MAE": mae
    })

    # Save actual and predicted values
    all_actuals.extend(y_test.tolist())
    all_predictions.extend(predictions.tolist())

    # Print detailed results for last 4 weeks
    if week >= 4:
        print(
            pd.DataFrame({
                "Date": weekly_test["Date"],
                "Actual": y_test,
                "Predicted": predictions
            }).to_string(index=False)
        )

# Convert results into a table
results_df = pd.DataFrame(results)

print("\n8-Week Backtesting Results:")
print(results_df.to_string(index=False))

# Calculate overall MAE
overall_mae = mean_absolute_error(
    all_actuals,
    all_predictions
)

print("\nOverall 8-Week MAE:", round(overall_mae, 2))

# Save results as CSV
results_df.to_csv("backtest_results.csv", index=False)

print("\nResults saved successfully!")

# Plot weekly MAE
plt.figure(figsize=(10, 5))

plt.plot(
    results_df["Week"],
    results_df["MAE"],
    marker="o"
)

plt.xlabel("Week")
plt.ylabel("Mean Absolute Error")
plt.title("8-Week Walk-Forward Backtesting MAE")

plt.xticks(range(1, 9))
plt.grid(True)
plt.tight_layout()

plt.savefig("backtest_mae.png")
plt.show()

print("\nBacktesting completed!")
# Inspect last 35 days
print("\nLast 35 Days Attendance:")

print(
    df[[
        "Date",
        "Attendance",
        "School_Open",
        "Day",
        "Rainy_Day"
    ]].tail(35).to_string(index=False)
)

# Count zero attendance rows
print("\nZero Attendance Rows:")
print((df["Attendance"] == 0).sum())

# Check school opening status
print("\nSchool Open Distribution:")
print(df["School_Open"].value_counts())
# Check monthly school status
print("\nMonthly School Status:")

df["Month"] = df["Date"].dt.month

print(
    df.groupby("Month").agg(
        Total_Days=("Date", "count"),
        Open_Days=("School_Open", "sum"),
        Total_Attendance=("Attendance", "sum")
    )
)

# Find last open school date
print("\nLast Open School Date:")

print(
    df[df["School_Open"] == True][
        ["Date", "Attendance"]
    ].tail(10).to_string(index=False)
)