import pandas as pd
from sklearn.metrics import mean_absolute_error
df=pd.read_csv('attendance_data.csv')
print(df.head())