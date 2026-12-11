import pandas as pd
import numpy as np
df = pd.read_csv('attendance_data.csv')

df['Date']=pd.to_datetime(df['Date'])
df = df.sort_values("Date")
train=df[df['Date']<'2026-10-01']
test=df[df['Date']>='2026-10-01']
weekday_average=train.groupby('Day')['Attendance'].mean()
print(weekday_average)
test=test.copy()
test["Predicted_Attendance"] = test["Day"].map(weekday_average)
mae = np.mean(np.abs(test["Attendance"] - test["Predicted_Attendance"]))

print("Mean Absolute Error (MAE):", round(mae, 2))