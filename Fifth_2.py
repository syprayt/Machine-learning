import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = sns.load_dataset("tips")
print(df.head())

df_2 = df[['total_bill', 'tip']]

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_2)

pca = PCA(n_components=1)

X_pca = pca.fit_transform(df_scaled)

df_pca = pd.DataFrame(X_pca, columns=['PC1'])

df_compare = pd.concat([df_2.reset_index(drop=True), df_pca], axis=1)

print(df_compare.head())

variance_ratio = pca.explained_variance_ratio_

print("Explained variance ratio:", variance_ratio)
print("Total variance retained:", variance_ratio.sum())
#2D
plt.figure(figsize=(6,4))
plt.scatter(df_2['total_bill'], df_2['tip'], alpha=0.6)
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Original 2D Data (total_bill vs tip)")
plt.show()

#1D

plt.figure(figsize=(6,2))

plt.scatter(X_pca, np.zeros_like(X_pca), alpha=0.6)
plt.yticks([])
plt.xlabel("PC1 (1D PCA Representation)")
plt.title("1D PCA Projection of Data")
plt.show()