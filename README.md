# 🧮 Credit Scoring Model

Predict an individual's creditworthiness using historical financial data, feature engineering, and machine learning classification algorithms. This project is ideal for financial institutions, credit agencies, and anyone interested in risk prediction based on behavioral and transactional data.

---

## 📌 Project Objective

To develop a machine learning model that can **predict the likelihood of a customer defaulting** on a loan using features such as income, loan amount, credit history, and other derived indicators.

---

## 🧠 Approach

We use classification algorithms such as:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The pipeline includes:
- Exploratory Data Analysis (EDA)
- Feature Engineering (log transformations, binary encoding)
- Model Training & Evaluation
- Performance Visualization (Confusion Matrix, ROC-AUC Curve)

---

## 📊 Dataset Overview

We use a **synthetic financial dataset** that includes:

| Feature         | Description                                   |
|----------------|-----------------------------------------------|
| `Income`        | Applicant's monthly income                   |
| `Loan_Amount`   | Amount requested for the loan                |
| `term`          | Loan duration in months (12, 24, 36, 60)     |
| `credit_history`| Whether the applicant has a credit history   |
| `Defaulted`     | Target variable (0 = No, 1 = Yes)            |

---

## 🔍 Exploratory Data Analysis (EDA)

- Histograms for numerical distributions (`Income`, `Loan Amount`)
- Count plots for categorical features (`term`, `credit_history`)
- Correlation heatmap to analyze relationships between features
- Class distribution check (to identify imbalance)

---

## ⚙️ Feature Engineering

- Binary encoding of loan term (`term_binary`)
- Log transformation of skewed features (`Income`, `Loan Amount`)
- Feature scaling using `StandardScaler`

---

## 🧪 Model Evaluation

We evaluate using the following metrics:

- **Accuracy**
- **Precision, Recall, F1-Score**
- **ROC-AUC Score**
- **Confusion Matrix Visualization**

---

## 📈 Results

| Model              | Accuracy | ROC-AUC | Comments                          |
|-------------------|----------|---------|-----------------------------------|
| Logistic Regression | 82%     | 0.85      | Interpretable, baseline model     |
| Decision Tree       | 84%      | 0.87       | Easy to visualize, risk of overfit|
| Random Forest       | 88%      | 0.92     | Robust, high performance          |

> NOTE: Metrics will vary based on your dataset.

## 📦 Releases

- **[v1.0.0 - Initial Release](https://github.com/pranavm107/codeAlpha_credit_scoring_model/releases/tag/v1.0.0)**  
  Includes full data processing, EDA, model training (Logistic, Decision Tree, Random Forest), and evaluation visuals.

---
