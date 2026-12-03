# Telco Customer Churn Prediction

Data Mining term project: binary classification of telecom customer churn using Decision Tree, SVM and Random Forest, with SMOTE for class imbalance.

**Author:** Civan Yasin AKMAN (220303011)

## Goal

Predict whether a customer will leave the company (`Churn`: Yes / No). The project covers all steps end-to-end: preprocessing, modeling, evaluation and interpretation.

## Dataset

- Source: Kaggle, "Telco Customer Churn" (IBM sample dataset)
- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- 7043 customers, 21 columns (`customerID`, 19 features, 1 target)
- Target `Churn`: 1869 Yes (26.5%) / 5174 No (73.5%), so the classes are imbalanced
- The data is anonymous; `customerID` was removed because it has no predictive value

## Preprocessing

1. **Missing values:** 11 blank values in `TotalCharges` (read as text) converted to numbers and filled with the median
2. **Outliers:** IQR method on `tenure`, `MonthlyCharges`, `TotalCharges`; no outliers found
3. **Encoding:** `Churn` mapped to 1/0; other categorical columns One-Hot encoded (`drop_first=True`), giving 30 features
4. **Split:** 80% train / 20% test, stratified
5. **Scaling:** `StandardScaler` (mean 0, std 1), fitted on the training data only
6. **Class balancing:** SMOTE on the training data only (1495/4139 to 4139/4139); the test set keeps its real distribution

## Models

- Decision Tree
- SVM (RBF kernel)
- Random Forest (100 trees)

Hyperparameters (`max_depth`, `C`) were selected by F1 score on a validation split of the training data. The final models were retrained on the full training set and evaluated once on the test set.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.759 | 0.532 | 0.749 | 0.622 | 0.843 |
| SVM | 0.757 | 0.532 | 0.719 | 0.611 | 0.816 |
| Decision Tree | 0.725 | 0.488 | 0.741 | 0.588 | 0.812 |

**Best model: Random Forest.** Combining many trees gives more stable results than a single Decision Tree.

![ROC curves](outputs/roc_all.png)

![Confusion matrices](outputs/confusion_matrices.png)

### Key findings

- Most important features: `tenure`, contract type, fiber optic internet, electronic check payment
- Churn is 42.7% for month-to-month contracts versus 2.8% for two-year contracts
- Newer customers leave more easily

![Feature importance](outputs/feature_importance.png)

### Limitations

- Data comes from a single company and period
- Accuracy is about 76% because of the class imbalance (predicting "No" for everyone gives 73.5%); SMOTE increased Recall at the cost of some Accuracy
- Precision is 53%, so not every predicted churner actually leaves
- Feature importance shows association, not causation
- Models were tuned only lightly

## Project structure

```
.
├── telco_churn.ipynb                          # full notebook (code + outputs)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv       # dataset
├── requirements.txt                           # Python dependencies
├── Report_220303011_CivanYasinAkman.pdf       # 1-page project report
└── outputs/                                   # figures and results table
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook telco_churn.ipynb
```

Run all cells from top to bottom. Make sure the CSV file is in the same folder as the notebook. Figures are saved to the `outputs/` folder.
