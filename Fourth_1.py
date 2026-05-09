import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn import linear_model, metrics
from sklearn.ensemble import RandomForestRegressor

cars = pd.read_csv('Car_Prices_Poland_Kaggle.csv')
cars = cars.sample(frac=1, random_state=42).reset_index(drop=True)
print("First 20 rows")
print(cars.head(20))

print("\nStatistical Summary")
print(cars.describe())

print("\nDataset Info")
cars.info()

plt.figure(figsize=(14, 5))
cars['mark'].value_counts().plot(kind='bar')
plt.title('Distribution of Car Brands')
plt.xlabel('Brand')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
plt.close("all")

plt.figure(figsize=(14, 5))
cars['year'].value_counts().sort_index().plot(kind='bar')
plt.title('Distribution of Production Years')
plt.xlabel('Year')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
plt.close("all")

for col in ['price', 'year', 'mileage', 'vol_engine']:
    plt.figure(figsize=(10, 2))
    sns.boxplot(x=cars[col])
    plt.title(f'Boxplot: {col}')
    plt.tight_layout()
    plt.show()
    plt.close("all")

corr_cols = ['mileage', 'price', 'year', 'vol_engine']
corr = cars[corr_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()
plt.close("all")

mark_dummies = pd.get_dummies(cars['mark'], prefix='mark')
fuel_dummies = pd.get_dummies(cars['fuel'], prefix='fuel')

cars = pd.merge(cars, mark_dummies, left_index=True, right_index=True)
cars = pd.merge(cars, fuel_dummies,  left_index=True, right_index=True)

cols_to_drop = ['city', 'generation_name', 'province', 'fuel', 'model', 'mark']
cars = cars.drop(columns=[c for c in cols_to_drop if c in cars.columns])

cars = cars[cars['price']      <= 1_300_000]
cars = cars[cars['mileage']    <= 1_200_000]
cars = cars[cars['vol_engine'] <= 7_000]
cars = cars.dropna()

print(f"\nDataset shape after cleaning: {cars.shape}")

X = cars.drop(columns=['price']).to_numpy()
y = cars['price'].to_numpy()

print(f"X shape: {X.shape} | y shape: {y.shape}")


#Task 2B

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def train_and_evaluate(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = metrics.mean_squared_error(y_test, y_pred)
    mae = metrics.mean_absolute_error(y_test, y_pred)
    print(f"\n{name}")
    print(f"  MSE : {mse:,.2f}")
    print(f"  MAE : {mae:,.2f}")
    print(f"  RMSE: {np.sqrt(mse):,.2f}")
    return {'Model': name, 'MSE': mse, 'MAE': mae, 'RMSE': np.sqrt(mse)}

lr_results = train_and_evaluate(
    linear_model.LinearRegression(),
    X_train, X_test, y_train, y_test,
    'Linear Regression'
)


#Task 2C

rf_results = train_and_evaluate(
    RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=-1),
    X_train, X_test, y_train, y_test,
    'Random Forest'
)

results_df = pd.DataFrame([lr_results, rf_results]).set_index('Model')
print("\nModel Comparison")
print(results_df)

results_df[['MSE', 'MAE']].plot(kind='bar', figsize=(9, 5),
                                 title='Model Comparison: MSE and MAE')
plt.ylabel('Error Value')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
plt.close("all")

results_df[['RMSE']].plot(kind='bar', figsize=(6, 4), color=['steelblue', 'coral'],
                           title='Model Comparison: RMSE (lower = better)')
plt.ylabel('RMSE (PLN)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
plt.close("all")

best = results_df['MAE'].idxmin()