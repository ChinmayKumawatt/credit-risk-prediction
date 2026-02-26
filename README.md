# 🏦 Credit Risk Prediction using Machine Learning

## 📌 Project Overview

This project builds an end-to-end machine learning pipeline to predict the probability of loan default using the **Home Credit Default Risk** dataset. The objective is to help financial institutions identify high-risk applicants early and support data-driven lending decisions.

The project demonstrates a production-style workflow including data cleaning, feature preprocessing, model comparison, hyperparameter tuning, and evaluation under class imbalance.

---

## 🎯 Business Problem

Loan defaults create significant financial risk for lenders. Accurately identifying risky applicants enables:

* Better credit approval decisions
* Reduced default losses
* Improved risk-based pricing
* More efficient capital allocation

**Goal:** Predict whether a client will default (`TARGET = 1`) or not (`TARGET = 0`).

---

## 📊 Dataset

* **Source:** Home Credit Default Risk (Kaggle)
* **Rows:** ~307,000
* **Original Features:** 122
* **Final Features after cleaning:** 81
* **Target imbalance:** ~8% defaulters

⚠️ Due to size and licensing, the dataset is not included in this repository.

---

## 🔧 Project Pipeline

### 1️⃣ Data Cleaning

* Dropped columns with >50% missing values
* Converted incorrect data types
* Removed identifier leakage risks
* Preserved informative missingness

### 2️⃣ Train-Test Split

* Stratified split to preserve class distribution
* Prevented data leakage

### 3️⃣ Preprocessing (ColumnTransformer)

**Numerical features**

* Median imputation
* Standard scaling

**Categorical features**

* Most-frequent imputation
* One-hot encoding (`handle_unknown="ignore"`)

✅ Fully pipeline-safe and reproducible.

---

## 🤖 Models Compared

| Model               | Accuracy   | ROC-AUC    |
| ------------------- | ---------- | ---------- |
| Logistic Regression | ~0.919     | ~0.742     |
| Random Forest       | ~0.920     | ~0.708     |
| **XGBoost (Tuned)** | **~0.705** | **~0.755** |

> **Note:** Accuracy is misleading due to heavy class imbalance (~92% non-defaults). ROC-AUC is the primary evaluation metric.

---

## ⚙️ XGBoost Tuning

RandomizedSearchCV was used to optimize key boosting parameters.

**Best Parameters:**

* `n_estimators`: 600
* `learning_rate`: 0.05
* `max_depth`: 4
* `subsample`: 0.8
* `colsample_bytree`: 0.7
* `min_child_weight`: 5
* `scale_pos_weight`: ~11.38

---

## 📈 Key Insights

### 🔹 Imbalance Awareness

* Dataset is highly imbalanced (~8% positives)
* Accuracy alone is misleading
* ROC-AUC used as primary metric

### 🔹 Model Behavior

* Logistic Regression performed surprisingly strong → signal is partly linear
* Random Forest struggled with high-dimensional sparse features
* Tuned XGBoost achieved best ranking performance

### 🔹 Boosting Dynamics Observed

* Shallow trees (depth=4) performed best
* Lower learning rate required more estimators
* Subsampling improved generalization

---

## 💼 Business Interpretation

The tuned XGBoost model can help lenders:

* Flag high-risk applicants early
* Reduce expected default losses
* Improve credit decision automation
* Support risk-based pricing strategies

Even modest ROC improvements in credit risk translate to meaningful financial impact.

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* XGBoost
* Matplotlib / Seaborn

---

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/credit-risk-prediction.git
cd credit-risk-prediction
pip install -r requirements.txt
```

Open the notebook and run all cells.

---

## 📌 Future Improvements

* SHAP-based model explainability
* Feature engineering from auxiliary tables
* Threshold optimization for business cost
* Streamlit/Flask deployment
* Advanced imbalance techniques (SMOTE, focal loss)

---

## 👤 Author

**Chinmay Kumawat**
Machine Learning Enthusiast

---

⭐ If you found this project useful, consider giving it a star!
