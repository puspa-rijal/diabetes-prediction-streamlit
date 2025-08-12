# train_model.py
import pandas as pd
import numpy as np
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
dataset = pd.read_csv('diabetes.csv')  # keep in same folder

# Features & target
X = dataset.drop(columns='Outcome', axis=1)
y = dataset['Outcome']

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=2
)

# Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model & scaler
joblib.dump(model, 'log_reg_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model and scaler saved successfully!")
