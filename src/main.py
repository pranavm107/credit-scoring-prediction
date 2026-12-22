from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'synthetic_credit_dataset.csv'
OUTPUT_DIR = ROOT / 'output'
CHART_DIR = OUTPUT_DIR / 'charts'
MODEL_DIR = OUTPUT_DIR / 'models'
TARGET = 'Defaulted'
ID_COLUMNS = ['Customer_ID']
RANDOM_STATE = 42


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'Dataset not found: {DATA_PATH}')
    data = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    if TARGET not in data.columns:
        raise ValueError(f'Missing target column: {TARGET}')
    data[TARGET] = pd.to_numeric(data[TARGET], errors='raise').astype(int)
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError('Defaulted must contain only 0 and 1.')
    return data


def create_eda(data):
    sns.set_theme(style='whitegrid')
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(data['Income'], bins=15, edgecolor='black')
    axes[0].set_title('Income Distribution')
    axes[1].hist(data['Loan_Amount'], bins=15, edgecolor='black')
    axes[1].set_title('Loan Amount Distribution')
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'income_loan_distributions.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    data[TARGET].value_counts().sort_index().plot(kind='bar', ax=ax)
    ax.set_title('Default Class Distribution')
    ax.set_xlabel('Defaulted (0 = No, 1 = Yes)')
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'class_distribution.png', dpi=160)
    plt.close(fig)

    numeric = data.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(numeric.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('Numeric Feature Correlation')
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'correlation_heatmap.png', dpi=160)
    plt.close(fig)


def build_models(features):
    scaled = ColumnTransformer([('numeric', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())]), features)], remainder='drop')
    unscaled = ColumnTransformer([('numeric', SimpleImputer(strategy='median'), features)], remainder='drop')
    return {
        'Logistic Regression': Pipeline([('preprocessing', scaled),
            ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE))]),
        'Decision Tree': Pipeline([('preprocessing', unscaled),
            ('classifier', DecisionTreeClassifier(max_depth=4, min_samples_leaf=2,
                class_weight='balanced', random_state=RANDOM_STATE))]),
        'Random Forest': Pipeline([('preprocessing', unscaled),
            ('classifier', RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                class_weight='balanced', random_state=RANDOM_STATE))]),
        'K-Nearest Neighbors': Pipeline([('preprocessing', scaled),
            ('classifier', KNeighborsClassifier(n_neighbors=5, weights='distance'))])
    }


def evaluate_models(models, X_train, X_test, y_train, y_test):
    rows = []
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        print(f'\nTraining: {name}')
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        rows.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, pred),
            'Precision': precision_score(y_test, pred, zero_division=0),
            'Recall': recall_score(y_test, pred, zero_division=0),
            'F1-Score': f1_score(y_test, pred, zero_division=0),
            'ROC-AUC': roc_auc_score(y_test, probability)
        })
        print(classification_report(y_test, pred, labels=[0, 1],
            target_names=['No Default', 'Default'], zero_division=0))
        print('Confusion matrix:\n', confusion_matrix(y_test, pred, labels=[0, 1]))
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0, 1],
            display_labels=['No Default', 'Default'], cmap='Blues', colorbar=False, ax=ax)
        ax.set_title(f'{name} - Confusion Matrix')
        fig.tight_layout()
        slug = name.lower().replace(' ', '_').replace('-', '')
        fig.savefig(CHART_DIR / f'{slug}_confusion_matrix.png', dpi=160)
        plt.close(fig)
        joblib.dump(model, MODEL_DIR / f'{slug}.joblib')
    results = pd.DataFrame(rows).sort_values(['F1-Score', 'Recall'], ascending=False)
    results.to_csv(OUTPUT_DIR / 'model_comparison.csv', index=False)
    return results


def create_comparison_charts(results, models, X_test, y_test):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    ax = results.set_index('Model')[metrics].plot(kind='bar', figsize=(12, 6), ylim=(0, 1.05))
    ax.set_title('Classification Model Performance Comparison')
    ax.set_ylabel('Score')
    ax.set_xlabel('')
    ax.legend(loc='lower right')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(CHART_DIR / 'model_comparison.png', dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle='--', label='Random baseline')
    ax.set_title('ROC Curves')
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'roc_curves.png', dpi=160)
    plt.close(fig)


def main():
    data = load_data()
    print('Dataset shape:', data.shape)
    print('\nMissing values:\n', data.isnull().sum())
    print('\nTarget distribution:\n', data[TARGET].value_counts())
    create_eda(data)
    features = [c for c in data.columns if c not in ID_COLUMNS + [TARGET]]
    X = data[features].apply(pd.to_numeric, errors='coerce')
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    print(f'\nTraining rows: {len(X_train)} | Testing rows: {len(X_test)}')
    models = build_models(features)
    results = evaluate_models(models, X_train, X_test, y_train, y_test)
    create_comparison_charts(results, models, X_test, y_test)
    print('\n=== MODEL COMPARISON ===')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print(f'\nOutputs saved in: {OUTPUT_DIR}')
    print('Caution: this is a small synthetic dataset; results are illustrative only.')


if __name__ == '__main__':
    main()
