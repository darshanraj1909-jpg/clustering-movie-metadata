import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv('/content/movie_metadata1.csv')

features = ['director_facebook_likes', 'actor_3_facebook_likes']
df_kmeans = df.dropna(subset=features)

X = df_kmeans[features].values


plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c='gray', s=30, alpha=0.5)
plt.title('Initial Scatter Plot: Director vs Actor 3 Facebook Likes')
plt.xlabel('Director Facebook Likes')
plt.ylabel('Actor 3 Facebook Likes')
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_


plt.figure(figsize=(10, 7))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']

for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1],
                s=30, c=colors[i], label=f'Cluster {i+1}', alpha=0.6)


plt.scatter(centroids[:, 0], centroids[:, 1],
            s=200, c='yellow', marker='*', edgecolor='black', label='Centroids')

plt.title('K-Means Clustering (k=5): Director vs Actor 3 FB Likes')
plt.xlabel('Director Facebook Likes')
plt.ylabel('Actor 3 Facebook Likes')
plt.legend()
plt.show()


print("\n--- Coordinates of the 5 Cluster Centroids ---")
for i, coord in enumerate(centroids):
    print(f"Cluster {i+1} Centroid: [Director Likes: {coord[0]:.2f}, Actor 3 Likes: {coord[1]:.2f}]")