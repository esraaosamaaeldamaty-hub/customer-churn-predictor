
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load cleaned data
data = pd.read_csv("clean_churn.csv")

# 2. Separate features and target
y = data["Churn"].map({"Yes": 1, "No": 0})
X = data.drop(columns=["Churn"])

# 3. Convert categorical features into numeric columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create the model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

# 6. Train the model
model.fit(X_train, y_train)

print("Model training completed!")

# 7. Display the top 5 important features
importances = pd.Series(
    model.feature_importances_,
    index=X.columns
)

print("\nTop 5 Important Features:")
print(importances.sort_values(ascending=False).head(5))
