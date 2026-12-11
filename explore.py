import pandas as pd

data = pd.read_csv("churn.csv")

print(data.shape)
print(data.columns.tolist())
print(data.info())
print(data["Churn"].value_counts())