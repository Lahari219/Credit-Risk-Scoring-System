import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Create model folder if not exists
# -------------------------------
os.makedirs("model", exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("data/loan_data.csv")

# -------------------------------
# Drop Loan_ID (not useful)
# -------------------------------
data.drop("Loan_ID", axis=1, inplace=True)

# -------------------------------
# Handle Missing Values
# -------------------------------
for column in data.columns:

    if data[column].dtype == "object":
        data[column] = data[column].fillna(data[column].mode()[0])

    else:
        data[column] = data[column].fillna(data[column].median())

# -------------------------------
# Encode Categorical Columns
# -------------------------------
label_encoders = {}

categorical_columns = data.select_dtypes(include="object").columns

for column in categorical_columns:

    encoder = LabelEncoder()

    data[column] = encoder.fit_transform(data[column])

    label_encoders[column] = encoder

# -------------------------------
# Features & Target
# -------------------------------
X = data.drop("Loan_Status", axis=1)

y = data["Loan_Status"]

# -------------------------------
# Save Feature Columns
# -------------------------------
joblib.dump(X.columns.tolist(), "model/feature_columns.pkl")

# -------------------------------
# Train Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

joblib.dump(scaler, "model/scaler.pkl")

# -------------------------------
# Train Random Forest
# -------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=10
)

model.fit(X_train, y_train)

# -------------------------------
# Save Model
# -------------------------------
joblib.dump(model, "model/credit_model.pkl")

joblib.dump(label_encoders, "model/label_encoders.pkl")

# -------------------------------
# Evaluate
# -------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n======================================")
print(" CREDIT RISK SCORING MODEL")
print("======================================")

print(f"\nAccuracy : {accuracy*100:.2f}%")

print("\nClassification Report\n")

print(classification_report(y_test, predictions))

print("\n======================================")
print("Model Saved Successfully!")
print("======================================")

print("\nSaved Files:")

print("✓ credit_model.pkl")

print("✓ scaler.pkl")

print("✓ feature_columns.pkl")

print("✓ label_encoders.pkl")