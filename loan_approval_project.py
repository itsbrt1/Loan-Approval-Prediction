
# =======================
# 1. Import Libraries
# =======================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn import metrics

# =======================
# 2. Load Dataset
# =======================
data = pd.read_csv("LoanApprovalPrediction.csv")

print("First 5 rows:")
print(data.head())

# =======================
# 3. Data Preprocessing
# =======================

# Drop Loan_ID
if 'Loan_ID' in data.columns:
    data = data.drop(['Loan_ID'], axis=1)

# 🔥 Fix 'Dependents' column
data['Dependents'] = data['Dependents'].replace('3+', 3)
data['Dependents'] = pd.to_numeric(data['Dependents'], errors='coerce')

# ✅ Handle missing values (CORRECT WAY)
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = data[col].fillna(data[col].mode()[0])
    else:
        data[col] = data[col].fillna(data[col].mean())

# ✅ Encode categorical variables
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

print("\nMissing values after cleaning:")
print(data.isna().sum())

# =======================
# 4. Visualization
# =======================

plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# =======================
# 5. Splitting Dataset
# =======================

X = data.drop(['Loan_Status'], axis=1)
Y = data['Loan_Status']

# 🔥 Feature Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.4, random_state=1
)

# =======================
# 6. Model Training
# =======================

models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=7),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVC": SVC(),
    "LogisticRegression": LogisticRegression(max_iter=1000)
}

print("\nTraining Accuracy:")
for name, model in models.items():
    model.fit(X_train, Y_train)
    pred = model.predict(X_train)
    print(f"{name}: {metrics.accuracy_score(Y_train, pred)*100:.2f}%")

# =======================
# 7. Testing Accuracy
# =======================

print("\nTesting Accuracy:")
for name, model in models.items():
    model.fit(X_train, Y_train)
    pred = model.predict(X_test)
    print(f"{name}: {metrics.accuracy_score(Y_test, pred)*100:.2f}%")

# =======================
# 8. Final Model
# =======================

best_model = RandomForestClassifier(n_estimators=100, random_state=7)
best_model.fit(X_train, Y_train)

print("\nModel trained successfully!")