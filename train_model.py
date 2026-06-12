import pandas as pd

# Load dataset (semicolon separated)
df = pd.read_csv('student-mat.csv', sep=';')

# Basic info
print("Shape:", df.shape)
print("\nColumn Names:\n", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nFirst 5 Rows:\n", df.head())

#=============================================================

# Create Pass/Fail label from G3
df['PassFail'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

# Check distribution
print("Pass/Fail Distribution:")
print(df['PassFail'].value_counts())
print("\nIn percentage:")
print(df['PassFail'].value_counts(normalize=True) * 100)

# Drop G1, G2, G3 (as we decided)
df = df.drop(columns=['G1', 'G2', 'G3'])

print("\nNew Shape after dropping G1, G2, G3:", df.shape)
print("Remaining Columns:", df.columns.tolist())

#==========================================================

from sklearn.preprocessing import LabelEncoder

# Identify categorical columns
cat_cols = df.select_dtypes(include='object').columns.tolist()
print("Categorical Columns to Encode:", cat_cols)

# Encode each categorical column
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print("\nData Types After Encoding:")
print(df.dtypes)
print("\nFirst 5 Rows After Encoding:")
print(df.head())



#====================================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Separate features and label
X = df.drop(columns=['PassFail'])
y = df['PassFail']

print("Features Shape:", X.shape)
print("Label Shape:", y.shape)

# Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Set Size:", X_train.shape)
print("Testing Set Size:", X_test.shape)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nScaling Done Successfully")


#=======================================================
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Define all 4 models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42)
}

# Train and evaluate each model
print("Model Training Results:")
print("-" * 45)

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name}: {acc * 100:.2f}%")

print("-" * 45)
best_model = max(results, key=results.get)
print(f"Best Model: {best_model} ({results[best_model]*100:.2f}%)")


#==============================================================
from sklearn.model_selection import cross_val_score
import numpy as np

print("Cross Validation Results (5-Fold):")
print("-" * 45)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    print(f"{name}:")
    print(f"  Scores: {[round(s*100, 2) for s in cv_scores]}")
    print(f"  Mean: {cv_scores.mean()*100:.2f}%  |  Std: {cv_scores.std()*100:.2f}%")

print("-" * 45)



#==============================================================
import pandas as pd
import matplotlib.pyplot as plt

# Get feature importances from Random Forest
rf_model = models['Random Forest']
feature_names = X.columns.tolist()
importances = rf_model.feature_importances_

# Create a sorted dataframe
feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=False).reset_index(drop=True)

print("Feature Importances (Random Forest):")
print(feat_df.to_string())

# Plot
plt.figure(figsize=(10, 8))
plt.barh(feat_df['Feature'][::-1], feat_df['Importance'][::-1], color='steelblue')
plt.xlabel('Importance Score')
plt.title('Feature Importance - Random Forest')
plt.tight_layout()
plt.show()

# Top 5 features
top5 = feat_df['Feature'].head(5).tolist()
print("\nTop 5 Features Selected:", top5)

#=================================================================


import joblib
import os

# Use only top 5 features
X_top5 = df[top5]
y = df['PassFail']

# Split again with top 5 features
X_train5, X_test5, y_train5, y_test5 = train_test_split(X_top5, y, test_size=0.2, random_state=42)

# Scale again
scaler5 = StandardScaler()
X_train5_scaled = scaler5.fit_transform(X_train5)
X_test5_scaled = scaler5.transform(X_test5)

# Retrain and evaluate
print("Retrained Model Accuracies (Top 5 Features):")
print("-" * 45)

trained_models = {}
for name, model in models.items():
    model.fit(X_train5_scaled, y_train5)
    y_pred5 = model.predict(X_test5_scaled)
    acc5 = accuracy_score(y_test5, y_pred5)
    trained_models[name] = model
    print(f"{name}: {acc5 * 100:.2f}%")

print("-" * 45)

# Save models
os.makedirs('models', exist_ok=True)

joblib.dump(trained_models['Logistic Regression'], 'models/logistic.pkl')
joblib.dump(trained_models['Decision Tree'],        'models/decision_tree.pkl')
joblib.dump(trained_models['Random Forest'],        'models/random_forest.pkl')
joblib.dump(trained_models['SVM'],                  'models/svm.pkl')
joblib.dump(scaler5,                                'models/scaler.pkl')
joblib.dump(top5,                                   'models/top5_features.pkl')

print("\nAll models and scaler saved in /models folder successfully!")