import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
df = pd.read_csv("dataset.csv")

# Show first rows
print("First 5 Rows:")
print(df.head())

# Handle missing values robustly:
# 1. Drop columns that are completely empty
# 2. Keep rows that have at least 50% non-missing values
df = df.dropna(axis=1, how='all')
min_non_na = max(1, int(df.shape[1] * 0.5))
df = df.dropna(thresh=min_non_na)
if df.shape[0] == 0:
    print("Insufficient complete rows after dropping; attempting to fill missing values.")
    df = pd.read_csv("dataset.csv")
    df = df.dropna(axis=1, how='all')
    df = df.ffill().bfill()
    df = df.dropna(thresh=min_non_na)
if df.shape[0] == 0:
    raise SystemExit("No data available after handling missing values; aborting.")

# Convert categorical columns into numeric
df = pd.get_dummies(df, drop_first=True)

# Select Features and Target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Visualize Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nMachine Learning Project Completed!")