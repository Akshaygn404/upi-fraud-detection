import streamlit as st
import pandas as pd
import numpy as np
import shap
import sqlite3
import datetime
import os

from xgboost import XGBClassifier


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data")
db_path = os.path.join(BASE_DIR, "database", "fraud_logs.db")


X_train = pd.read_csv(os.path.join(data_path, "X_train_smote.csv"))
y_train = pd.read_csv(os.path.join(data_path, "y_train_smote.csv")).values.ravel()


model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)


explainer = shap.TreeExplainer(model)

def init_db():
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        amount REAL,
        risk_score INTEGER,
        prediction TEXT,
        reason1 TEXT,
        reason2 TEXT,
        reason3 TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()


def log_transaction(amount, risk_score, prediction, reasons):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO transactions (timestamp, amount, risk_score, prediction, reason1, reason2, reason3)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        str(datetime.datetime.now()),
        amount,
        risk_score,
        prediction,
        reasons[0] if len(reasons) > 0 else "",
        reasons[1] if len(reasons) > 1 else "",
        reasons[2] if len(reasons) > 2 else ""
    ))

    conn.commit()
    conn.close()


st.title("UPI Fraud Detection System")

st.sidebar.header("Enter Transaction Details")

amount = st.sidebar.number_input("Transaction Amount", min_value=1.0, value=1000.0)
velocity_1hr = st.sidebar.slider("Transactions in last 1 hour", 0, 15, 1)
velocity_24hr = st.sidebar.slider("Transactions in last 24 hours", 1, 50, 5)
is_new_merchant = st.sidebar.selectbox("New Merchant?", [0,1])

merchant = st.sidebar.selectbox("Merchant Category", ["Food","Shopping","Grocery","Utilities","Travel"])
time = st.sidebar.selectbox("Time of Day", ["morning","afternoon","evening","night"])
day = st.sidebar.selectbox("Day of Week", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
city = st.sidebar.selectbox("City", ["Chennai","Bangalore","Mumbai","Delhi","Hyderabad"])

input_dict = {
    "transaction_amount": amount,
    "velocity_1hr": velocity_1hr,
    "velocity_24hr": velocity_24hr,
    "is_new_merchant": is_new_merchant,
}


for col in X_train.columns:
    if col not in input_dict:
        input_dict[col] = 0


input_dict[f"merchant_category_{merchant}"] = 1
input_dict[f"time_of_day_{time}"] = 1
input_dict[f"day_of_week_{day}"] = 1
input_dict[f"city_{city}"] = 1


input_df = pd.DataFrame([input_dict])
input_df = input_df[X_train.columns]


if st.button("Check Fraud Risk"):

    prob = model.predict_proba(input_df)[0][1]
    risk_score = int(prob * 100)

    st.subheader(f"Risk Score: {risk_score}/100")

    if risk_score > 70:
        st.error("High Risk Transaction")
        prediction_label = "Fraud"
    elif risk_score > 30:
        st.warning("Medium Risk Transaction")
        prediction_label = "Suspicious"
    else:
        st.success("Low Risk Transaction")
        prediction_label = "Normal"


    shap_values = explainer.shap_values(input_df)[0]
    feature_names = input_df.columns

    top_idx = np.argsort(np.abs(shap_values))[::-1][:3]

    def explain_feature(feature):
        if "velocity_1hr" in feature:
            return "High transaction frequency in a short time"
        elif "velocity_24hr" in feature:
            return "Unusual daily transaction activity"
        elif "transaction_amount" in feature:
            return "Transaction amount is higher than usual"
        elif "is_new_merchant" in feature:
            return "Transaction with a new merchant"
        elif "time_of_day_night" in feature:
            return "Transaction occurred at night (high-risk time)"
        else:
            return f"{feature} influenced the prediction"

    st.subheader("Top Reasons")

    reasons = []
    for i in top_idx:
        reason = explain_feature(feature_names[i])
        reasons.append(reason)
        st.write(f"- {reason}")

 
    log_transaction(amount, risk_score, prediction_label, reasons)


st.subheader("Fraud Analytics Dashboard")

conn = sqlite3.connect(db_path)
df_logs = pd.read_sql("SELECT * FROM transactions", conn)
conn.close()

if not df_logs.empty:

    st.write("### Total Transactions:", len(df_logs))

    st.write("### Prediction Distribution:")
    st.write(df_logs["prediction"].value_counts())

    st.write("### Average Risk Score:")
    st.write(round(df_logs["risk_score"].mean(), 2))

    st.write("### Recent Transactions")
    st.dataframe(df_logs.tail(10))
else:
    st.info("No transactions logged yet.")