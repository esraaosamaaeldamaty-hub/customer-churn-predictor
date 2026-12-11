# Customer Churn Predictor

A beginner-friendly machine learning project that predicts whether a
telecom customer is likely to cancel their service, with a Streamlit interface.

## Dataset
Telco Customer Churn (from Kaggle): 7,043 customers, 21 columns.
About 26.5% of customers left (imbalanced data).

## What I did
1. Explored the data and found `TotalCharges` was stored as text.
2. Cleaned it: converted to numbers, removed 11 rows (all new customers
   with tenure = 0), dropped `customerID`.
3. Converted text columns to numbers (one-hot encoding) and split
   the data 80% train / 20% test (stratified).
4. Trained a Random Forest (100 trees, class_weight="balanced").
5. Evaluated on the test set.
6. Saved the model and built a Streamlit app with an adjustable threshold.

## Results (test set, 1,407 customers)
| Threshold | Accuracy | Recall (leave) | Precision (leave) |
|-----------|----------|----------------|-------------------|
| 0.50      | 76.8%    | 67%            | 55%               |
| 0.35      | 71.4%    | 81%            | 48%               |

Lower threshold = catch more customers who will leave, but more false alarms.

## How to run
pip install -r requirements.txt
python save_model.py
python -m streamlit run app.py

## Limitations
- In the app, TotalCharges is estimated as tenure × monthly charges.
- Feature importance shows what the model relies on, not what causes churn.
- The threshold was chosen after looking at test results (fine for learning,
  but a real project would use a separate validation set).