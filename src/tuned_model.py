import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib
df=pd.read_csv('attendance_data.csv')
df['Date']=pd.to_datetime(df['Date'])
df=df.sort_values('Date')
train = df[df["Date"] < "2026-10-01"]
test = df[df["Date"] >= "2026-10-01"]
feature = ['School_Open', 'Day', 'Rainy_Day']
X_train=train[feature]
Y_train=train['Attendance']
X_test=test[feature]
Y_test=test['Attendance']
preprocessor = ColumnTransformer(
    transformers=[
        ("weekday", OneHotEncoder(handle_unknown="ignore"), ["Day"])
    ],
    remainder="passthrough"
)
tscv = TimeSeriesSplit(n_splits=5)
best_score = float("inf")
best_depth = None
best_model = None

for depth in [3, 5, 7]:

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=100,
            max_depth=depth,
            random_state=42
        ))
    ])

    cv_scores = cross_val_score(
        model,
        X_train,
        Y_train,
        cv=tscv,
        scoring="neg_mean_absolute_error"
    )

    cv_mae = -cv_scores.mean()

    print("Depth:", depth)
    print("CV MAE:", round(cv_mae, 2))

    if cv_mae < best_score:
        best_score = cv_mae
        best_depth = depth
        best_model = model

print("Best depth:", best_depth)
print("Best CV MAE:", round(best_score, 2))

print("CV MAE for each fold:", -cv_scores)
print("Average CV MAE:", round(-cv_scores.mean(), 2))
print("Training data dates:", train["Date"].min(), "to", train["Date"].max())
print("Training rows:", len(X_train))
best_model.fit(X_train, Y_train)
joblib.dump(best_model, "attendance_model.pkl")
print("Model saved successfully!")

predictions = best_model.predict(X_test)


mae = mean_absolute_error(Y_test, predictions)
print("Random Forest MAE:", round(mae, 2))
print("Actual:", list(Y_test[:10]))
print("Predicted:", predictions[:10].round(2))
print("Test rows:", len(Y_test))
plt.figure(figsize=(12, 5))

plt.plot(test['Date'], Y_test, label='Actual Attendance')
plt.plot(test['Date'], predictions, label='Predicted Attendance')

plt.xlabel('Date')
plt.ylabel('Attendance')
plt.title('Actual vs Predicted Attendance')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()