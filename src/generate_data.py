import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
start_date = datetime(2026, 1, 1)
end_date = datetime(2026, 12, 31)
total_students = 500
records = []
holidays = [
    datetime(2026, 1, 1),
    datetime(2026, 3, 23),
    datetime(2026, 5, 1),
    datetime(2026, 8, 14),
    datetime(2026, 12, 25)
]
random.seed(42)
current_date = start_date
while current_date<=end_date:
    day_name = current_date.strftime("%A")
    is_weekend = day_name in ["Saturday", "Sunday"]
    is_holiday = current_date in holidays

    term_flag = current_date.month not in [6, 7, 12]

    school_open = not is_weekend and not is_holiday and term_flag
    rainy_day=random.random() <0.15
    if not school_open:
        attendance = 0
        expected_attendance = 0

    else:
        base_attendance = 450
        expected_attendance = 450

        if rainy_day:
            base_attendance -= 30

        attendance = random.randint(
            base_attendance - 20,
            base_attendance + 20
    )
    records.append({        "Date": current_date,       
                            "Day": day_name,
                            "Is_Weekend": is_weekend,
                            "Is_Holiday": is_holiday,
                            "School_Open": school_open,
                            "Rainy_Day": rainy_day,
                            "Term_Flag": term_flag,
                            "Attendance": attendance,
                            "Expected_Attendance": expected_attendance
                            })
    current_date += timedelta(days=1)
df=pd.DataFrame(records)
print(df)
df.to_csv('attendance_data.csv',index=False)