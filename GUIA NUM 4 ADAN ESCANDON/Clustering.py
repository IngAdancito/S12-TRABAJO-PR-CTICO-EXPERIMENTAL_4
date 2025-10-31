from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

X, _ = make_blobs(n_samples=200, centers=3, random_state=42)

print("Forma de los datos (puntos, coordenadas):", X.shape)
print("Primeros 5 puntos de datos:\n", X[:5])


kmeans = KMeans(n_clusters=3, random_state=42, n_init=10) 
kmeans.fit(X)


plt.figure(figsize=(8, 6))

plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap="viridis", s=30, label='Puntos Clustered')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            c="red", 
            marker="X", 
            s=200, 
            label='Centroides') # 

plt.title("Clustering con KMeans")
plt.xlabel("Característica 1")
plt.ylabel("Característica 2")
plt.legend()
plt.grid(True)
plt.show()

print("\n--- Resultados del Clustering ---")
print("Centroides de los clusters:\n", kmeans.cluster_centers_)