import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- تجهيز الداتا (نفس الخطوة 4) ---
data = pd.read_csv("clean_churn.csv")
y = data["Churn"].map({"Yes": 1, "No": 0})
X = data.drop(columns=["Churn"])
X = pd.get_dummies(X, drop_first=True, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- تدريب الموديل (نفس الخطوة 5) ---
model = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

# --- الامتحان ---
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print()
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print()
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

from sklearn.metrics import accuracy_score, classification_report

# Get churn probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Test a lower classification threshold
threshold = 0.35
y_pred_new = (y_prob >= threshold).astype(int)

print("\nResults with threshold =", threshold)
print("Accuracy:", accuracy_score(y_test, y_pred_new))
print(classification_report(y_test, y_pred_new, target_names=["No", "Yes"]))
