import pandas as pd

df = pd.read_csv("data/sample_data.csv")
print(df.isnull())
print(df.isnull().sum())