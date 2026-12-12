import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
df=pd.read_csv('attendance_data.csv')
df['Date']=pd.to_datetime(df['Date'])
df=df.sort_values('Date')
train = df[df["Date"] < "2026-10-01"]
test = df[df["Date"] >= "2026-10-01"]
feature = ['Term_Flag', 'Day', 'Rainy_Day']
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
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    ))
])
model.fit(X_train,Y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(Y_test, predictions)
print("Random Forest MAE:", round(mae, 2))
print(mean_absolute_error)