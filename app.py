
import streamlit as st
import pandas as pd
import joblib
from supabase_client import supabase

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_files():
    model = joblib.load("logistic_model.pkl")
    columns = joblib.load("logistic_model_columns.pkl")
    return model, columns


try:
    model, model_columns = load_files()
except Exception as e:
    st.error("Could not load the model files.")
    st.exception(e)
    st.stop()


st.title("Customer Churn Predictor")
st.write(
    "Enter customer details to estimate the probability "
    "of leaving the company."
)

st.sidebar.header("Prediction Settings")

threshold = st.sidebar.slider(
    "Churn Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

st.sidebar.info(
    "Lower thresholds identify more potential churners, "
    "but may produce more false alarms."
)

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing", ["No", "Yes"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

with col2:
    phone = st.selectbox("Phone Service", ["No", "Yes"])

    if phone == "No":
        multiple = "No phone service"
        st.selectbox(
            "Multiple Lines",
            ["No phone service"],
            disabled=True
        )
    else:
        multiple = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )

    internet = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )

    if internet == "No":
        online_security = "No internet service"
        online_backup = "No internet service"
        device = "No internet service"
        tech = "No internet service"

        st.selectbox(
            "Online Security",
            ["No internet service"],
            disabled=True
        )
        st.selectbox(
            "Online Backup",
            ["No internet service"],
            disabled=True
        )
        st.selectbox(
            "Device Protection",
            ["No internet service"],
            disabled=True
        )
        st.selectbox(
            "Tech Support",
            ["No internet service"],
            disabled=True
        )
    else:
        online_security = st.selectbox(
            "Online Security", ["No", "Yes"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["No", "Yes"]
        )
        device = st.selectbox(
            "Device Protection", ["No", "Yes"]
        )
        tech = st.selectbox(
            "Tech Support", ["No", "Yes"]
        )

with col3:
    if internet == "No":
        tv = "No internet service"
        movies = "No internet service"

        st.selectbox(
            "Streaming TV",
            ["No internet service"],
            disabled=True
        )
        st.selectbox(
            "Streaming Movies",
            ["No internet service"],
            disabled=True
        )
    else:
        tv = st.selectbox(
            "Streaming TV", ["No", "Yes"]
        )
        movies = st.selectbox(
            "Streaming Movies", ["No", "Yes"]
        )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=18.0,
        max_value=120.0,
        value=70.0,
        step=1.0
    )

    st.caption(
        "Total charges are estimated as tenure × monthly charges."
    )


if st.button("Predict Churn", type="primary", use_container_width=True):

    customer = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
    }

    row = pd.DataFrame([customer])

    row = pd.get_dummies(
        row, drop_first=True, dtype=int
    )

    row = row.reindex(
        columns=model_columns,
        fill_value=0
    )

    probability = model.predict_proba(row)[0][1]
    prediction = int(probability >= threshold)

    if prediction == 1:
        prediction_text = "May leave"
    else:
        prediction_text = "May stay"

    st.divider()
    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Churn Probability",
            f"{probability:.1%}"
        )
        st.progress(float(probability))

    with result_col2:
        if prediction == 1:
            st.error("Prediction: Customer may leave")
        else:
            st.success("Prediction: Customer may stay")

    st.caption(
        f"Classification threshold: {threshold:.2f}"
    )

    # Save the prediction to Supabase
    try:
        supabase.table("predictions").insert(
            {
                "churn_probability": float(probability),
                "prediction": prediction_text,
                "model_name": "Logistic Regression"
            },
            returning="minimal"
        ).execute()

        st.success("Prediction saved to database successfully!")

    except Exception as e:
        st.error("Could not save prediction to database.")
        st.exception(e)

    st.warning(
        "This is an educational prediction. "
        "Total charges are estimated, so results may differ "
        "from predictions using actual customer billing data."
    )
