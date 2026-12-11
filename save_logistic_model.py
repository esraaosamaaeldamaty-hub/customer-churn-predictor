
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Load the cleaned dataset
data = pd.read_csv("clean_churn.csv")

# Separate features and target
y = data["Churn"].map({"Yes": 1, "No": 0})
X = data.drop(columns=["Churn"])

# Encode categorical features
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create the Logistic Regression model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# Train the model
model.fit(X_train, y_train)

# Save the model and feature columns
joblib.dump(model, "logistic_model.pkl")
joblib.dump(X.columns.tolist(), "logistic_model_columns.pkl")

print("Logistic Regression model saved successfully.")
print("Feature columns saved successfully.")
