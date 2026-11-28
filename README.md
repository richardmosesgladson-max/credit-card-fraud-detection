# 💳 Credit Card Fraud Detection

> Detecting fraud in real-time with 92% precision using Machine Learning — because missing one fraud costs more than flagging ten good transactions.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

---

## 🚨 The Problem

Out of 15,936 credit card transactions, only **73 were fraud (0.46%)**.

This is a classic **imbalanced problem**. A model that says "everything is safe" will still get 99.5% accuracy — but it will miss every single fraud.

The real goal is not accuracy. The goal is to **catch fraud without blocking genuine customers.**

## 📊 Dataset

- **Source:** Kaggle - Credit Card Fraud Detection
- **Rows:** 15,936 transactions
- **Features:** 30 (Time, Amount, V1 - V28 PCA-transformed)
- **Target:** `Class` (0 = Legitimate, 1 = Fraud)
- **Fraud Ratio:** 0.46%

## 🛠️ What I Did

### 1. Data Cleaning
- Checked missing values — found 1 corrupted row where Class + Amount were NaN, removed it
- Removed 53 duplicate transactions
- No other missing values

### 2. Preprocessing
- **V1 - V28:** Already PCA-scaled, left untouched
- **Time & Amount:** Scaled with `StandardScaler` to bring them to mean 0, std 1
- Why? Time (0 - 172k) and Amount (0 - 25k) were on a much larger scale than V1-V28. Without scaling, distance-based models would think Time is 1000x more important.

### 3. Handling Imbalance
- Used **Stratified Train-Test Split** (80/20) to keep fraud ratio same in train and test
- Used `class_weight='balanced'` instead of blindly applying SMOTE
- This penalizes the model more when it misses a fraud

### 4. Models Compared

| Model | Precision (Fraud) | Recall (Fraud) | F1-Score |
| :--- | :--- | :--- | :--- |
| Logistic Regression | Baseline | Baseline | Baseline |
| **Random Forest** | **0.92** | **0.73** | **0.81** |

**Final Model Chosen:** Random Forest Classifier (100 trees)


**In simple words:**
- **Precision 92%:** When model says "Fraud", it is right 92% of the time. Very few false alarms.
- **Recall 73%:** Out of 15 frauds, model caught 11 frauds.
- **Normal Customers:** 100% correctly classified. No genuine customer blocked unnecessarily.

## 📈 Why Random Forest Won

1. Handles non-linear patterns in V1-V28 better than Logistic Regression
2. Robust to outliers in Amount
3. `class_weight='balanced'` helped it focus on minority fraud class without oversampling

## 🚀 How To Run

```bash
# Clone repo
git clone https://github.com/your-username/credit-card-fraud-detection.git

# Install dependencies
pip install pandas scikit-learn matplotlib joblib

# Run notebook
Open fraud-detection.ipynb in Google Colab / Jupyter

Richard Moses Gladson.I
Aspiring AI Engineer | Bengaluru
GitHub: github.com/richardmosesgladson-max
LinkedIn: www.linkedin.com/in/richard-moses-gladson-a09821390

## 🏆 Results
