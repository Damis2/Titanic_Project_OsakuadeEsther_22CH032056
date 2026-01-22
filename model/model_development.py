# model/model_development.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load Data
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("Error: train.csv not found. Make sure it is in the 'model' folder.")
    exit()

# 2. Select Features
# We use: Pclass, Sex, Age, SibSp, Fare
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
target = 'Survived'

# 3. Preprocessing
# Fill missing Age with the median
df['Age'] = df['Age'].fillna(df['Age'].median())
# Fill missing Fare (just in case)
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# Encode Sex: male = 0, female = 1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Drop rows that still have missing values (if any)
df = df.dropna(subset=features)

X = df[features]
y = df[target]

# 4. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
preds = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, preds):.2f}")

# 6. Save Model
joblib.dump(model, 'titanic_survival_model.pkl')
print("Success! Model saved as 'titanic_survival_model.pkl'")