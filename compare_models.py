
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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

# Define the models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])
}


from sklearn.metrics import confusion_matrix

# Train and evaluate the models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    })

    print(f"\n{name} Confusion Matrix:")
    print(cm)

# Display comparison results
results_df = pd.DataFrame(results)

print("\nModel Comparison Results:")
print(results_df.round(3).to_string(index=False))
