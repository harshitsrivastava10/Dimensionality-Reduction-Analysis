# Dimensionality Reduction Techniques

## Project Overview
This repository contains the deliverables for Week 4 (Task 3) of the AI/ML Internship. It demonstrates the implementation and comparison of dimensionality reduction techniques used to simplify high-dimensional data while retaining critical information.

## Methodology
The pipeline utilizes Scikit-Learn's native `load_digits` dataset, which consists of 1,797 samples of handwritten digits, each containing 64 features (representing an 8x8 grid of pixel intensities). 

To visualize this complex data on a 2D plane, two algorithms were implemented:
1. **PCA (Principal Component Analysis):** A linear approach focused on maximizing global variance.
2. **t-SNE (t-Distributed Stochastic Neighbor Embedding):** A non-linear, probabilistic approach focused on preserving local neighborhood structures.

Both algorithms reduced the feature space from 64 dimensions to 2.

## Repository Contents
* `dim_reduction_demo.py`: The Python script containing data scaling, model fitting, and Seaborn visualization logic.
* `docs/comparison_report.md`: A detailed report contrasting the theoretical mechanics, practical results, and optimal use cases of both algorithms.
* `images/`: Exported `.png` scatter plots comparing the clustering effectiveness of PCA vs. t-SNE.