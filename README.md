# 🎬 Movie Box Office Clustering Analysis

## Overview
This repository contains Python scripts that apply unsupervised machine learning techniques to segment movies based on their financial performance, specifically their **Budget** and **Gross Revenue**. 

By applying clustering algorithms, we can identify natural groupings of movies—such as "Low Budget / High Return Sleeper Hits," "High Budget Flops," and "Blockbuster Successes"—without needing pre-labeled data. 

## 🧠 Clustering Concepts Explained

This project explores two foundational clustering algorithms:

### 1. K-Means Clustering
K-Means is a **partitioning** algorithm that divides a dataset into *K* distinct, non-overlapping groups (clusters). 
* **How it works:** You tell the algorithm how many clusters you want ($K$). It randomly places $K$ "centroids" (center points) on the graph. It then assigns every data point (movie) to the nearest centroid. The centroids then move to the actual center of their assigned points, and the process repeats until the clusters stop changing.
* **Pros & Cons:** It is very fast and efficient for large datasets. However, you have to guess the correct number of clusters beforehand (often using the "Elbow Method"), and it assumes clusters are roughly spherical.
* **In this project:** K-Means is used to quickly segment the movies into clear financial tiers.

### 2. Hierarchical Clustering (Agglomerative)
Hierarchical clustering is a **bottom-up** approach that builds a tree of clusters, known as a *dendrogram*.
* **How it works:** It starts by treating every single movie as its own cluster. It then finds the two most similar (closest) movies and merges them into a new cluster. It repeats this process—merging the closest clusters together—until all movies are grouped into one giant trunk. 
* **Ward's Method:** This project uses Ward's linkage, which minimizes the variance within the clusters being merged, resulting in very tightly knit, compact groups.
* **Pros & Cons:** The major advantage is that you **do not** need to choose the number of clusters in advance; you can simply look at the generated dendrogram and "cut" the tree at a height that makes sense for your analysis. However, it is computationally heavy and slower on massive datasets.

## 📂 Repository Files
* `movie_metadata1.csv`: The raw dataset containing movie financial data.
* `hierarchical_clustering.py`: Script to sample the data, compute Ward's linkage, and generate a visual dendrogram.
* `extract_clusters.py`: (Optional/Extended script) Extracts specific clusters using `fcluster` and plots them on a 2D scatter plot.

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed along with the following libraries:
```bash
pip install pandas matplotlib scipy scikit-learn
