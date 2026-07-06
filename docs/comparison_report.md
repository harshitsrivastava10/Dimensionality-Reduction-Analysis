# Dimensionality Reduction: PCA vs. t-SNE

This report analyzes the effectiveness of two primary dimensionality reduction techniques—Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE)—applied to a high-dimensional dataset (64-dimensional pixel data of handwritten digits).

## 1. Principal Component Analysis (PCA)
* **Underlying Mechanic:** PCA is a fast, linear algorithm. It works by identifying the axes (Principal Components) that maximize the variance within the dataset. It projects the data onto a lower-dimensional subspace while trying to preserve the global structure and distance between data points.
* **Effectiveness:** In our digit dataset, compressing 64 dimensions into 2 using PCA resulted in a highly overlapping, crowded visualization. Because it is strictly linear, PCA struggles to untangle complex, non-linear relationships inherent in image data.
* **Ideal Use Case:** Feature extraction for preprocessing before feeding data into another machine learning model, removing noise, and improving computational training times.

## 2. t-SNE
* **Underlying Mechanic:** t-SNE is a non-linear, probabilistic algorithm. It calculates the probability that two points are neighbors in the high-dimensional space and attempts to minimize the divergence of that probability distribution in the lower-dimensional space. It prioritizes preserving *local* structures (keeping similar points close together).
* **Effectiveness:** As seen in the visualizations, t-SNE vastly outperformed PCA in separating the digit classes. It successfully grouped identical digits into highly distinct, isolated clusters, proving its power in handling non-linear data manifolds.
* **Ideal Use Case:** Data exploration and 2D/3D visualization of highly complex datasets (like genomics, NLP embeddings, or image processing). 

## 3. Key Trade-offs
1. **Computational Cost:** PCA relies on standard matrix operations (eigenvectors) and computes almost instantly. t-SNE is highly computationally expensive and scales poorly with massive datasets.
2. **Usage Context:** PCA can be applied to new, unseen data, making it a permanent part of a predictive pipeline. t-SNE is purely a visualization tool; it cannot map new, unseen data points onto an existing plot.