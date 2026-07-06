import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Ensure images directory exists
os.makedirs('images', exist_ok=True)
sns.set_theme(style="darkgrid")

print("--- Step 1: Loading High-Dimensional Dataset ---")
# The Digits dataset has 64 dimensions (8x8 pixel grids)
digits = load_digits()
X = digits.data
y = digits.target

print(f"Original Dataset Shape: {X.shape} (Samples, Dimensions)")

# Scaling is crucial for PCA to treat all features equally
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data standardized successfully.\n")


# ==========================================
# ALGORITHM 1: Principal Component Analysis (PCA)
# ==========================================
print("--- Step 2: Executing PCA ---")
# Compressing 64 dimensions down to 2 principal components
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"PCA Shape: {X_pca.shape}")
print(f"Variance explained by these 2 components: {sum(pca.explained_variance_ratio_) * 100:.2f}%\n")

plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='tab10', s=60, alpha=0.8, legend='full')
plt.title('PCA: 64 Dimensions Reduced to 2')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.legend(title='Digit Class', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('images/pca_visualization.png', dpi=300)
print("PCA visualization saved.\n")


# ==========================================
# ALGORITHM 2: t-Distributed Stochastic Neighbor Embedding (t-SNE)
# ==========================================
print("--- Step 3: Executing t-SNE ---")
# t-SNE is computationally heavy, so we compress down to 2 dimensions for visualization
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
X_tsne = tsne.fit_transform(X_scaled)

print(f"t-SNE Shape: {X_tsne.shape}\n")

plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=y, palette='tab10', s=60, alpha=0.8, legend='full')
plt.title('t-SNE: 64 Dimensions Reduced to 2')
plt.xlabel('t-SNE Feature 1')
plt.ylabel('t-SNE Feature 2')
plt.legend(title='Digit Class', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('images/tsne_visualization.png', dpi=300)
print("t-SNE visualization saved.\n")

print("Dimensionality Reduction pipeline complete!")