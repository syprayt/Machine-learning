import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = sns.load_dataset("tips")

print(df.head())

print(df.info())
print(df.describe())

df_2 = df[['total_bill', 'tip', 'size']]

df_2.hist(figsize=(10, 5))
plt.tight_layout()
plt.show()

#Part B

df_2 = df_2.dropna()

X = df_2

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.plot(range(1, 11), inertia, marker='o')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters
print(df.head())

#Part C and D

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x='total_bill',
    y='tip',
    hue='Cluster',
    palette='viridis'
)

plt.title("Customer Clusters based on Total Bill and Tip")
plt.show()

cluster_summary = df.groupby('Cluster')[['total_bill', 'tip','size']].mean()
print(cluster_summary)

