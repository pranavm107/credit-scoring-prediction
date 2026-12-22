# Credit Scoring Prediction Using Supervised Machine Learning

A supervised binary-classification project that predicts whether a customer is likely to default on a loan (`Defaulted`: 0 = No, 1 = Yes).

This project is extended for the Week 2 Supervised Machine Learning task. It trains and compares four Scikit-learn classifiers using a common stratified train/test split.

## Algorithms implemented

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

## Dataset

The project uses `data/synthetic_credit_dataset.csv`. The target column is `Defaulted`. `Customer_ID` is excluded from training because it is an identifier, not a predictive feature. All available numeric predictor columns are used. The previous randomly generated `term` and `credit_history` columns have been removed from the modelling workflow because they are not part of the source CSV and would introduce artificial information.

**Important:** This is a small synthetic dataset. Results are for learning and demonstration, not real lending decisions or production credit-risk assessment.

## Evaluation metrics

Each model is evaluated on the same held-out test set using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

Recall and F1-score are important when assessing the minority default class. Accuracy should not be interpreted alone when the target classes are imbalanced.

## Project structure

```text
credit-scoring-prediction/
├── data/
│   └── synthetic_credit_dataset.csv
├── src/
│   └── main.py
├── output/
│   ├── charts/
│   ├── models/
│   └── model_comparison.csv  # generated when the script runs
├── requirements.txt
└── README.md
```

## Setup and execution

Python 3.9 or later is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the project
python src/main.py
```

Run the command from the repository root so the project-relative dataset path resolves correctly.

## Preprocessing and methodology

- Load the CSV using a project-relative path.
- Remove duplicate rows.
- Exclude the customer identifier and target from the feature matrix.
- Split the data into training and test sets using an 80:20 stratified split.
- Impute missing numeric values using the training pipeline.
- Standardize features for Logistic Regression and KNN.
- Use unscaled numeric features for Decision Tree and Random Forest.
- Apply class weighting to Logistic Regression, Decision Tree, and Random Forest to account for class imbalance.
- Train all four models with a fixed random state for reproducibility.

All imputation and scaling are fitted within Scikit-learn pipelines on training data, avoiding preprocessing leakage into the test set.

## Generated outputs

After running `python src/main.py`, inspect:

- `output/model_comparison.csv`: comparison table for all four classifiers.
- `output/charts/model_comparison.png`: metric comparison chart.
- `output/charts/roc_curves.png`: ROC curves.
- `output/charts/*_confusion_matrix.png`: individual confusion matrices.
- `output/charts/income_loan_distributions.png`: feature distributions.
- `output/charts/class_distribution.png`: target class distribution.
- `output/charts/correlation_heatmap.png`: numeric correlation heatmap.
- `output/models/*.joblib`: fitted Scikit-learn pipelines.

## Reproducibility and interpretation

The train/test split uses `random_state=42` and stratification. Model scores may still be unstable because the supplied dataset contains only a small number of records. Do not claim that one model is universally best based on this single split. Review recall, precision, F1-score, ROC-AUC, and the confusion matrix together.

## Week 2 task mapping

| Requirement | Implementation |
|---|---|
| Logistic Regression | `src/main.py` |
| Decision Tree | `src/main.py` |
| Random Forest | `src/main.py` |
| K-Nearest Neighbors | `src/main.py` |
| Training and prediction | Scikit-learn pipelines |
| Performance evaluation | Accuracy, precision, recall, F1-score, ROC-AUC |
| Model comparison | `output/model_comparison.csv` and chart |
