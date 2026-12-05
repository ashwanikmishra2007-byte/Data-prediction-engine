import pandas as pd

"""data= {
    "temperature": [24, 26, 23, 21],
    "humidity": [45, 50, 60, 72],
    "rainfall": [0, 0, 5, 12]
}

df= pd.DataFrame(data)"""

df= pd.read_csv("data/sample_data.csv")
print(df)
print(df.head())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.describe())