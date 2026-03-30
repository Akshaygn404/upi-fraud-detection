# 💳 Explainable UPI Fraud Detection System

An end-to-end machine learning system that detects fraudulent UPI transactions and explains predictions using SHAP (Explainable AI).

---

## 🚀 Overview

Fraud detection systems are often black boxes.  
This project builds a **transparent fraud detection engine** that not only predicts fraudulent transactions but also explains *why* a transaction is flagged.

---

## ✨ Key Features

- 🔍 Fraud detection using **XGBoost**
- ⚖️ Handles extreme class imbalance (~0.2%) using **SMOTE**
- 🧠 **SHAP-based explainability** for every prediction
- 📊 Risk score (0–100) with top contributing factors
- 🖥️ Interactive **Streamlit web application**
- 🗄️ **SQLite database** for logging and analytics
- 📈 Built-in fraud analytics dashboard

---

## 🧠 Problem Statement

Digital payment systems like UPI are highly vulnerable to fraud.  
Traditional models lack interpretability, making it difficult to trust predictions.

This project addresses:
- Fraud detection  
- Explainability  
- Real-time decision support  

---

## 📊 Dataset

- Synthetic UPI dataset generated using:
  - Behavioral modeling (user spending patterns)
  - Fraud pattern injection (velocity bursts, anomalies, new merchant interactions)
- Real-world characteristics:
  - Highly imbalanced (~0.2% fraud rate)
  - Log-normal transaction distribution
- Reference datasets (UPI + credit card fraud) used for pattern extraction

---

## ⚙️ Tech Stack

- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **XGBoost**
- **SHAP (Explainable AI)**
- **Streamlit**
- **SQLite**

---

## 🏗️ Project Workflow

1. **Data Generation**
   - Created realistic synthetic UPI transactions
   - Introduced fraud patterns with controlled overlap

2. **Preprocessing**
   - Feature encoding
   - Train-test split (stratified)

3. **Handling Imbalance**
   - Applied SMOTE to balance fraud class

4. **Model Training**
   - Logistic Regression (baseline)
   - Random Forest
   - XGBoost

5. **Evaluation**
   - F1 Score
   - ROC-AUC
   - Precision-Recall AUC

6. **Explainability**
   - SHAP-based feature attribution
   - Human-readable fraud reasoning

7. **Deployment**
   - Streamlit UI for real-time predictions

8. **Database Integration**
   - SQLite logging
   - Fraud analytics dashboard

---

## 🖥️ Streamlit App

Run the app locally:

```bash
streamlit run app/app.py