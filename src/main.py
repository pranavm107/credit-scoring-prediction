import pandas as pd
import matplotlib.pyplot as plt # for plotting
import seaborn as sns # it is used for plotting and data visualization
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier # Import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import roc_auc_score, roc_curve, ConfusionMatrixDisplay




#STEP 1: Load the dataset
df = pd.read_csv(r'C:\Users\ACER\Desktop\Credit_scoring_model\data\synthetic_credit_dataset.csv')

# Print the first 10 rows
print(df.head(100))
df['term'] = np.random.choice([12, 24, 36, 60], size=len(df))

# Function to generate credit history with 80% chance of having one
df["credit_history"] = np.where(np.random.rand(len(df)) < 0.8, 1, 0)

#STEP 2: Understand the data type and shape of the dataset
print(df.shape) # it prints the shape of the dataset
print(df.columns.tolist())  # list of column names
print(df.dtypes)  # data types of each column

#STEP 3: Preprocessing data

#1. check for missing values, use isnull() function to check the missing values
print(df.isnull().sum())

#2. fill missing values with mean
# we have no miissng values in the dataset, so we forward to next step

#3 check for summary statistics
# use describe() to see the summary statics of the data

print(df.describe()) # summary statistics that measures the central tendency, dispersion, and shape of the data that is nothing but the mean, median, mode, standard deviation, variance, minimum, and maximum values

# STEP 4: Data visualization

# 1. Distriburion of Numerical Features

#set seaborn theme
sns.set(style = 'whitegrid') # whitegrid is a seaborn theme
fig, axes = plt.subplots(1, 2, figsize = (14, 4)) # create a figure with 2 subplots, one for each feature anohter subplot is for the histogram, fig, axes represent the figure and axes used to plot the subplots, 1, 2, figsize = (14, 4) is the size of the figure that means 14 inches wide and 4 inches high

sns.histplot(df['Income'], kde = True, bins = 30, ax = axes[0]) # plot the histogram of the income feature, kde = True is used to plot a kernel density estimation curve, bins = 30 is used to set the number of bins, ax = axes[0] is used to specify the subplot
axes[0].set_title('Distribution of Income')

sns.histplot(df['Loan_Amount'], kde = True, bins = 30, ax = axes[1]) # plot the histogram of the Loan_Amount feature,
axes[1].set_title('Distribution of Loan Amount')

plt.tight_layout() # tight layout to make the plot look good
plt.show() # show the plot

# 2. Loan Term count plot
sns.countplot(x = 'term', data = df) # plot the loan term count, countplot is used to plot the count of each category, 
plt.title("Loan Term Ditribution")
plt.xlabel("Loan Term(Months)")
plt.ylabel("Count")
plt.show()

# 3. Credit history vs Defaulted
sns.countplot(x = 'credit_history', hue = 'Defaulted', data = df) # plot the loan term count
plt.title("Credit History vs Defaulted")
plt.xlabel("Credit History")
plt.ylabel("Count")
plt.legend(title='Defaulted')
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize = (8, 4))
sns.heatmap(df.corr(numeric_only = True), annot=True, cmap = 'coolwarm', fmt = ".2f")# plot the correlation heatmap
plt.title("Future Correlation Heatmap")
plt.show()
#Heatmap shows pairwise correlations between features.
#Helps identify strong, weak, or inverse relationships.
#Use it to choose features, remove redundancies, and understand your dataset better.
#In credit scoring:
    #Age ↓ → Defaults ↑
    #Term ↑ → Defaults ↑
    #Credit History ↑ → Defaults ↓

# Step 5: Feature Engneering

#1. Convert Categorical Features

#36 - 0 ad 60 - 1
# Convert 'term' (e.g., 36 or 60 months) to binary: 60 = 1 (long term), else 0 (short term)
df['term_binary'] = df['term'].apply(lambda x:1 if x==60 else 0)

#2. Create Derived Features
#Derived features are new features created from existing ones to help models learn better.
#Here, we are transforming the 'Income' and 'Loan_Amount' columns using a mathematical operation called log transformation.

df['log_income'] = np.log1p(df['Income']) # log of the income feature, Reduces skew in income
# Handle potential negative values in 'Loan_Amount' before applying log1p
df['log_loan_amount'] = np.log1p(df['Loan_Amount'].clip(lower=0)) # log of the loan amount feature, Compresses high loan values
#it Helps normalize data, Improves model performance,Prevents domination of large values in distance-based models

# 3. Feature Selection

features = ['log_income', 'log_loan_amount', 'credit_history'] # input columns (X), 
target = 'Defaulted' #  label/output column (y)

# STEP 6: Model Training


scaler = StandardScaler()
scale_features = ['log_income', 'log_loan_amount']
df[scale_features] = scaler.fit_transform(df[scale_features])

# Check Class Imbalance Before Model Training
# MODELING SECTION
X = df[features]
y = df[target]

# Check for class imbalance
print("Class distribution:\n", y.value_counts(normalize=True))
# train_test_split method
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'DecisionTree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
}

for name, model in models.items():
    print(f"\nModel: {name}")
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Moved scaling here
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # ROC-AUC Evaluation
    if hasattr(pipeline.named_steps['classifier'], "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
        print(f"ROC-AUC Score: {roc_auc:.2f}")
    else:
        print("ROC-AUC Score not available for this model.")
    
    # Confusion Matrix
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title(f"Confusion Matrix - {name}")
    plt.show()
