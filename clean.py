import pandas as pd

data = pd.read_csv("churn.csv")

# 1) تحويل TotalCharges لرقم
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# 2) نعرف كام صف طلع فاضي بعد التحويل
print("عدد الصفوف الفاضية:", data["TotalCharges"].isna().sum())
print(data[data["TotalCharges"].isna()][["tenure", "TotalCharges", "Churn"]])

# 3) نمسح الصفوف دي
data = data.dropna()

# 4) نشيل عمود customerID
data = data.drop(columns=["customerID"])

print("الشكل بعد التنضيف:", data.shape)

# 5) نحفظ النسخة النضيفة في ملف جديد
data.to_csv("clean_churn.csv", index=False)