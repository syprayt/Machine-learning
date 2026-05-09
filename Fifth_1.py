import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


df = pd.read_csv('Telco-Customer-Churn.csv')
print(df.head())
print(df.info())
print(df.describe())
print(df.value_counts())

categorical_features = ['Contract', 'PaymentMethod', 'InternetService']

for feature in categorical_features:
    print(f"\nValue counts for {feature}:\n")
    print(df[feature].value_counts())

    plt.figure(figsize=(6, 4))
    df[feature].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')

    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.show()

print(df['TotalCharges'].isnull().sum())
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print(df.head())

categorical_columns = df.select_dtypes(include=['object', 'category', 'str']).columns
categorical_columns = categorical_columns.drop('customerID')
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True, dtype=int)

print(df.head())

df = df.fillna(df.median(numeric_only=True))

df = df.drop(columns=['customerID'])

X = df.drop(columns=['Churn'])
y = df['Churn']

X = X.to_numpy()
y = y.to_numpy()

#Task 3B

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

#Task 3C

tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

y_pred_lr = model.predict(X_test)

y_pred_tree = tree_model.predict(X_test)

metrics = {
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_tree)
    ],
    "Precision": [
        precision_score(y_test, y_pred_lr),
        precision_score(y_test, y_pred_tree)
    ],
    "Recall": [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_tree)
    ],
    "F1-score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_tree)
    ]
}

results_df = pd.DataFrame(metrics)
print(results_df)

results_df.set_index("Model").plot(kind="bar", figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.show()