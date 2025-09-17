# Honest-Evaluation Project: Risk Profiling 🚦

This project implements a **rigorous, leakage-free evaluation** of driver risk using socio-demographic and behavioral data from INEGI, following an **MLOps-inspired workflow**. Unlike the original thesis, this project **exposes the true predictive performance**, avoiding inflated metrics caused by data leakage.

---

## 📊 Data Overview

- **Source:** [INEGI Traffic Accidents Data](https://www.inegi.org.mx/programas/accidentes/#datos_abiertos)  
- **Coverage:** 2010–2024  
- **Features:** socio-demographics, behavioral patterns, vehicle info, derived ratios  
- **Target:** involvement in accidents with injuries vs. only material damage  

---

## 🎯 Motivation

The original thesis included methodological shortcuts that **artificially boosted model performance**:

1. Feature engineering **applied on the entire dataset**, including future validation/test sets  
2. Target encoding **performed before splitting**, leaking label information  
3. SMOTE / SMOTEENN **applied before train/validation split**, further inflating results  

⚠️ These steps caused **data leakage**, producing overly optimistic metrics.  

✅ In this project, all transformations are **leakage-free**, enabling **honest and reproducible evaluation**.

---

## 🛠 Methodology

### 1️⃣ Leakage-Free Feature Engineering

- Compute all features, ratios, and target encodings **exclusively on training data**  
- Guarantees no contamination from validation/test sets  

### 2️⃣ Time-Aware Data Splitting

- **Training:** 2010–2019  
- **Validation:** 2021–2022  
- **Testing:** 2023–2024  

> Mimics real-world model deployment: future data is never available during training  

### 3️⃣ Resampling Strategies (Applied After Split)

- **Original dataset** (no resampling)  
- **SMOTE** — synthetic minority examples  
- **ENN + SMOTE** — cleans majority class edges and generates synthetic minority examples  

> Ensures resampling does not leak information across splits

### 4️⃣ Models Evaluated

| Model | Imbalance Handling |
|-------|------------------|
| Logistic Regression | `class_weight='balanced'` |
| LightGBM | `class_weight='balanced'` |
| XGBoost | `scale_pos_weight` tuned according to imbalance |
| CatBoost | `auto_class_weights='Balanced'` |

### 5️⃣ Metrics

- **Standard:** Accuracy, Precision, Recall, F1-score  
- **Advanced:** ROC-AUC, Matthews correlation coefficient (MCC) — robust to imbalanced datasets  

### 6️⃣ Reproducible, Scalable Pipeline

- **DVC:** versioning of datasets and pipeline steps  
- **MLflow:** logging experiments, metrics, and hyperparameters  
- **Chunked resampling:** memory-efficient SMOTE & ENN application on large datasets  

---

## 🔑 Key Insights

- Exposes the **true predictive power** of models on imbalanced data  
- Highlights the **gap between leakage-inflated metrics and honest evaluation**  
- Demonstrates the **critical impact of feature engineering, encoding, and resampling choices**  
- Shows trade-offs between **accuracy and recall** in imbalanced scenarios  
- Provides a **methodologically sound benchmark** for insurer risk profiling applications  

---

## 🚀 Results Snapshot

| Metric | Original Thesis (Leakage) | Honest Evaluation |
|--------|--------------------------|-----------------|
| MCC | ~0.89 | ~0.21 |
| Accuracy | ~0.95 | ~0.58 |
| Recall (minority) | Inflated | ~0.73 |

> True model performance reveals **substantial drop (~30% accuracy, MCC ~0.22)**, reflecting **real-world predictive limitations**.

> **Note:** This project follows a methodology similar to the original thesis. While it is not an exact replication, it faithfully reproduces the key steps—feature engineering, target encoding, resampling strategies—under a leakage-free framework. The goal is to provide a **honest, comparable evaluation** of predictive performance without inflating metrics.

