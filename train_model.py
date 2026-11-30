import pandas as pd

# Load dataset
data = pd.read_csv("dataset/diabetes.csv")

print("Original Dataset Shape:")
print(data.shape)

# Columns where zero can represent a missing/invalid measurement
columns_with_zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Replace 0 with NaN in selected columns
data[columns_with_zero_as_missing] = data[columns_with_zero_as_missing].replace(0, pd.NA)

# Check missing values after replacement
print("\nMissing Values After Replacing Invalid Zeros:")
print(data.isnull().sum())

#Outcome distribution
print("\nOutcome Distribution:")
print(data["Outcome"].value_counts())
print("\nOutcome Percentage:")
print(data["Outcome"].value_counts(normalize=True)*100)

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x="Outcome", data=data)

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
plt.ylabel("Number of Patients")

plt.show()

# Feature Correlation Analysis

import matplotlib.pyplot as plt
import seaborn as sns

# Calculate correlation between dataset columns
correlation = data.corr(numeric_only=True)

print("\nCorrelation with Outcome:")
print(correlation["Outcome"].sort_values(ascending=False))

# Plot correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    center=0
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# Separate input features and target variable

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print("\nInput Features Shape:")
print(X.shape)

print("\nTarget Variable Shape:")
print(y.shape)

print("\nInput Feature Names:")
print(X.columns.tolist())

print("\nTarget Values:")
print(y.unique())

# Split the dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and Testing Data Shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Feature Scaling

from sklearn.preprocessing import StandardScaler

# Create the scaler
scaler = StandardScaler()

# Fit scaler on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data using the same scaler
X_test_scaled = scaler.transform(X_test)

print("\nScaled Training Data Shape:")
print(X_train_scaled.shape)

print("\nScaled Testing Data Shape:")
print(X_test_scaled.shape)

print("\nFirst 5 Scaled Training Records:")
print(X_train_scaled[:5])

# Train Multiple Machine Learning Models

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Create the models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train each model
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"{name} trained successfully!")

print("\nAll models trained successfully.")

# Evaluate the trained models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

for name, model in models.items():

    # Predict using unseen test data
    y_pred = model.predict(X_test_scaled)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n{'=' * 40}")
    print(f"Model: {name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Compare model performance visually

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

model_names = []
accuracies = []

for name, model in models.items():
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    model_names.append(name)
    accuracies.append(accuracy * 100)

plt.figure(figsize=(9, 5))

sns.barplot(x=model_names, y=accuracies)

plt.title("Accuracy Comparison of ML Models")
plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# confusion matrix for the selected Random Forest model

best_model = models["Random Forest"]
best_predictions = best_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Diabetic", "Diabetic"],
    yticklabels=["Not Diabetic", "Diabetic"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

# Save the final trained model

import joblib
import os

os.makedirs("model", exist_ok=True)

joblib.dump(best_model, "model/diabetes_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nFinal Random Forest model saved successfully!")
print("Scaler saved successfully!")