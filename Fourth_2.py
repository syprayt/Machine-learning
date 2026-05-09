import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('spaceship_titanic_train.csv')
print("First 10 rows")
print(df.head(10))

print("\nUnique values: HomePlanet")
print(df['HomePlanet'].unique())

print("\nUnique values: Destination")
print(df['Destination'].unique())

print("\nNumber of unique Cabin value")
print(len(df['Cabin'].unique()))

df['Transported'] = df['Transported'].fillna(0).astype(int)
df['CryoSleep']   = df['CryoSleep'].fillna(0).astype(int)
df['VIP']         = df['VIP'].fillna(0).astype(int)

dummies = pd.get_dummies(df['Destination'])
df = pd.concat([df, dummies], axis=1)

df['HomePlanet'] = df['HomePlanet'].replace({
    'Europa': 1,
    'Earth':  2,
    'Mars':   3
})

print("\nStatistical Summary")
print(df.describe())

print("\nDataset Info")
df.info()

df.hist(figsize=(16, 12))
plt.suptitle("Feature Distributions", fontsize=14)
plt.tight_layout()
plt.show()

for col in ['Age', 'RoomService', 'FoodCourt', 'VRDeck']:
    plt.figure(figsize=(10, 2))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot: {col}')
    plt.show()

df.plot(kind='scatter', x='Age', y='RoomService', figsize=(8, 5),
        title='Age vs RoomService')
plt.show()

df[['RoomService', 'ShoppingMall', 'VRDeck', 'Spa', 'FoodCourt']].mean() \
  .plot(kind='bar', figsize=(8, 5), title='Average Passenger Spending')
plt.ylabel('Mean Value')
plt.tight_layout()
plt.show()

corr_cols = ['CryoSleep', 'Age', 'VIP', 'RoomService', 'FoodCourt',
             'ShoppingMall', 'Spa', 'VRDeck', 'Transported']
corr = df[corr_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

#Task1B

from sklearn.model_selection import train_test_split
from sklearn.linear_model  import LogisticRegression
from sklearn.metrics        import accuracy_score

X = df.drop(['Transported', 'PassengerId', 'Name', 'Cabin'], axis=1)
y = df['Transported']

X = X.select_dtypes(include='number')

X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTask 1B — Baseline Model")
print(f"Logistic Regression Accuracy: {accuracy:.4f}")


#Task 1C

from sklearn.ensemble  import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
model_lr  = LogisticRegression(max_iter=1000)
model_rf  = RandomForestClassifier(n_estimators=100, random_state=42)
model_knn = KNeighborsClassifier(n_neighbors=5)

model_lr.fit(X_train, y_train)
model_rf.fit(X_train, y_train)
model_knn.fit(X_train, y_train)

pred_lr  = model_lr.predict(X_test)
pred_rf  = model_rf.predict(X_test)
pred_knn = model_knn.predict(X_test)

acc_lr  = accuracy_score(y_test, pred_lr)
acc_rf  = accuracy_score(y_test, pred_rf)
acc_knn = accuracy_score(y_test, pred_knn)

print("\nTask 1C — Model Comparison")
print(f"Logistic Regression Accuracy : {acc_lr:.4f}")
print(f"Random Forest Accuracy       : {acc_rf:.4f}")
print(f"KNN Accuracy                 : {acc_knn:.4f}")

best_acc   = max(acc_lr, acc_rf, acc_knn)
final_name = {acc_lr: 'Logistic Regression',
              acc_rf: 'Random Forest',
              acc_knn: 'KNN'}[best_acc]

final_model       = {acc_lr: model_lr, acc_rf: model_rf, acc_knn: model_knn}[best_acc]
final_predictions = final_model.predict(X_test)

print(f"\nBest model: {final_name} ({best_acc:.4f})")

submission = pd.DataFrame()
submission['PassengerId'] = df.loc[X_test.index, 'PassengerId']
submission['Prediction']  = final_predictions
submission = submission[['PassengerId', 'Prediction']]

submission.to_csv('submission.csv', index=False)
print("\nPredictions saved to submission.csv")
print(submission.head())