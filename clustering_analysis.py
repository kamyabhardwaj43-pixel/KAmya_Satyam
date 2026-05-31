import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading data...")
data = pd.read_csv(r'C:\Users\user\OneDrive\Desktop\KAmya_Satyam\Real_Estate_Project.csv')
print(f"Data shape: {data.shape}")
print(f"\nFirst few rows:\n{data.head()}")

# Select numerical features for clustering
numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumerical columns: {numerical_cols}")

# Create feature matrix - fill NaN with 0 instead of dropping
X = data[numerical_cols].fillna(0)
print(f"Features shape: {X.shape}")
print(f"NaN values remaining: {X.isna().sum().sum()}")

# Standardize the features (important for clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n" + "="*60)
print("K-MEANS CLUSTERING")
print("="*60)

# Elbow method to find optimal number of clusters
inertias = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot elbow curve
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Inertia (Within-cluster sum of squares)', fontsize=12)
plt.title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Silhouette Score', fontsize=12)
plt.title('Silhouette Score vs Number of Clusters', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\user\OneDrive\Desktop\KAmya_Satyam\kmeans_elbow_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Elbow curve saved: kmeans_elbow_analysis.png")
plt.close()

# Perform K-means with optimal k (choosing k=3 based on common practice, but you can adjust)
optimal_k = 3
print(f"\nPerforming K-means clustering with k={optimal_k}")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

kmeans_silhouette = silhouette_score(X_scaled, kmeans_labels)
kmeans_db = davies_bouldin_score(X_scaled, kmeans_labels)

print(f"K-means Silhouette Score: {kmeans_silhouette:.4f}")
print(f"K-means Davies-Bouldin Score: {kmeans_db:.4f} (lower is better)")
print(f"Cluster sizes: {np.bincount(kmeans_labels)}")

# Add K-means labels to original data
data['kmeans_cluster'] = kmeans_labels

print("\n" + "="*60)
print("HIERARCHICAL CLUSTERING")
print("="*60)

# Perform hierarchical clustering with different linkage methods
linkage_methods = ['ward', 'complete', 'average', 'single']

print("\nComputing hierarchical clustering with different methods...")
hierarchical_models = {}

for method in linkage_methods:
    model = AgglomerativeClustering(n_clusters=optimal_k, linkage=method)
    hierarchical_models[method] = model.fit(X_scaled)

# Create a visualization of cluster dendrogram-like plot (showing linkage distances)
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Hierarchical Clustering Results (Different Linkage Methods)', 
             fontsize=14, fontweight='bold')

for idx, method in enumerate(linkage_methods):
    ax = axes[idx // 2, idx % 2]
    
    labels = hierarchical_models[method].labels_
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, 
                        cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    ax.set_title(f'{method.capitalize()} Linkage', fontsize=11, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} var)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} var)')
    plt.colorbar(scatter, ax=ax, label='Cluster')

plt.tight_layout()
plt.savefig(r'C:\Users\user\OneDrive\Desktop\KAmya_Satyam\hierarchical_clustering_results.png', dpi=300, bbox_inches='tight')
print("✓ Hierarchical clustering visualization saved: hierarchical_clustering_results.png")
plt.close()

# Use Ward linkage for final comparison (most common)
hierarchical_labels = hierarchical_models['ward'].labels_
data['hierarchical_cluster'] = hierarchical_labels

hierarchical_silhouette = silhouette_score(X_scaled, hierarchical_labels)
hierarchical_db = davies_bouldin_score(X_scaled, hierarchical_labels)

print(f"\nHierarchical Clustering (Ward Linkage, k={optimal_k})")
print(f"Hierarchical Silhouette Score: {hierarchical_silhouette:.4f}")
print(f"Hierarchical Davies-Bouldin Score: {hierarchical_db:.4f} (lower is better)")
print(f"Cluster sizes: {np.bincount(hierarchical_labels)}")

print("\n" + "="*60)
print("CLUSTERING COMPARISON")
print("="*60)

comparison_df = pd.DataFrame({
    'Metric': ['Silhouette Score', 'Davies-Bouldin Score'],
    'K-means': [f"{kmeans_silhouette:.4f}", f"{kmeans_db:.4f}"],
    'Hierarchical': [f"{hierarchical_silhouette:.4f}", f"{hierarchical_db:.4f}"]
})
print(f"\n{comparison_df.to_string(index=False)}")
print("\nNote: Higher Silhouette Score is better; Lower Davies-Bouldin Score is better")

# Visualize cluster comparison (if data has at least 2 numerical features)
if len(numerical_cols) >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Use first two principal components for visualization
    # pca already computed above in hierarchical clustering section
    
    # K-means
    scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, 
                               cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
    axes[0].set_title(f'K-means Clustering (k={optimal_k})\nSilhouette: {kmeans_silhouette:.4f}', 
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.colorbar(scatter1, ax=axes[0], label='Cluster')
    
    # Hierarchical
    scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=hierarchical_labels, 
                               cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
    axes[1].set_title(f'Hierarchical Clustering (k={optimal_k}, Ward)\nSilhouette: {hierarchical_silhouette:.4f}', 
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.colorbar(scatter2, ax=axes[1], label='Cluster')
    
    plt.tight_layout()
    plt.savefig(r'C:\Users\user\OneDrive\Desktop\KAmya_Satyam\clustering_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Cluster comparison visualization saved: clustering_comparison.png")
    plt.close()

# Save results to CSV
output_file = r'C:\Users\user\OneDrive\Desktop\KAmya_Satyam\clustering_results.csv'
data.to_csv(output_file, index=False)
print(f"\n✓ Results saved to: clustering_results.csv")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  1. kmeans_elbow_analysis.png - Elbow method and silhouette analysis")
print("  2. hierarchical_clustering_results.png - Hierarchical clustering with different linkage methods")
print("  3. clustering_comparison.png - Side-by-side K-means vs Hierarchical comparison")
print("  4. clustering_results.csv - Original data with cluster assignments")
