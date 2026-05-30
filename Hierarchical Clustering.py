import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

df = pd.read_csv('/content/movie_metadata1.csv')

features_hc = ['budget', 'gross']
df_hc = df.dropna(subset=features_hc)

df_sample = df_hc.sample(n=50, random_state=42)
X_hc = df_sample[features_hc].values

linked = linkage(X_hc, method='ward')

plt.figure(figsize=(12, 7))
dendrogram(linked,
           orientation='top',
           labels=df_sample.index.astype(str).tolist(),
           distance_sort='descending',
           show_leaf_counts=True)

plt.title('Hierarchical Clustering Dendrogram (Linkage: Ward)\nBased on Budget and Gross')
plt.xlabel('Movie Index (Sampled)')
plt.ylabel('Euclidean Distance (Ward Linkage)')
plt.show()