
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load cleaned data
data = pd.read_csv("clean_churn.csv")

# 2. Separate features and target
y = data["Churn"].map({"Yes": 1, "No": 0})
X = data.drop(columns=["Churn"])

# 3. Encode categorical features
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Train the model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# 6. Save the model and feature names
joblib.dump(model, "churn_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("Model saved to churn_model.pkl")
print("Feature names saved to model_columns.pkl")
print("Number of features:", len(X.columns))
