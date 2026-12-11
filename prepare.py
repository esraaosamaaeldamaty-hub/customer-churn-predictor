
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("clean_churn.csv")

# 1. Separate target and features
y = data["Churn"].map({"Yes": 1, "No": 0})
X = data.drop(columns=["Churn"])

# 2. Convert categorical features into numeric columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("Features shape:", X.shape)

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

print("Churn rate in training set:", y_train.mean())
print("Churn rate in testing set:", y_test.mean())
