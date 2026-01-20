# /model/model_development.py

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Dataset
# We use a direct URL to ensure the code runs without needing to manually download the CSV
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
try:
    df = pd.read_csv(url)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# 2. Feature Selection
# Features: Pclass, Sex, Age, SibSp, Fare. Target: Survived
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
target = 'Survived'

df = df[features + [target]]

# 3. Data Preprocessing

# a. Handling missing values
# Age often has missing values; we fill them with the median age
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fare can occasionally be missing (rarely); fill with median
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# b. Encoding Categorical Variables
# Sex: Male -> 0, Female -> 1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# c. Feature Scaling
# Random Forest is tree-based and generally does not require scaling.

# 4. Split Data
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Implement Algorithm: Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate Model
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred))
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")

# 7. Save the trained model
save_path = 'titanic_survival_model.pkl'
with open(save_path, 'wb') as f:
    pickle.dump(model, f)

print(f"\nModel saved successfully as '{save_path}'")

# 8. Demonstrate Reloading
with open(save_path, 'rb') as f:
    loaded_model = pickle.load(f)
    print("Model reloaded successfully for verification.")