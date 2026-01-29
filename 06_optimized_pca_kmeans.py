import pandas as pd
import numpy as np
import time
import warnings
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress warnings
warnings.filterwarnings('ignore')

# Configuration
INPUT_FILE = 'f:/Unsupervised ML Project/processed_data.csv'
MODEL_DIR = 'f:/Unsupervised ML Project/models'
OUTPUT_DIR = 'f:/Unsupervised ML Project'

print("="*80)
print("OPTIMIZED K-MEANS + PCA CLUSTERING")
print("Systematic Grid Search for Best Silhouette Score")
print("="*80)

# Load data
print("\nLoading processed data...")
df = pd.read_csv(INPUT_FILE)

if 'readmitted' in df.columns:
    X = df.drop(columns=['readmitted'])
    outcomes = df['readmitted']
else:
    X = df
    outcomes = None

print(f"Data shape: {X.shape}")
print(f"Features: {X.shape[1]}")

# Grid search parameters
PCA_COMPONENTS = range(2, 11)  # 2 to 10 PCA components
N_CLUSTERS = range(2, 11)      # 2 to 10 clusters

# Optimized KMeans parameters (like your friend's code)
KMEANS_PARAMS = {
    'init': 'k-means++',
    'max_iter': 600,
    'n_init': 50,  # Many restarts for better quality
    'random_state': 42
}

print(f"\nGrid Search Configuration:")
print(f"  PCA Components: {list(PCA_COMPONENTS)}")
print(f"  Cluster Numbers: {list(N_CLUSTERS)}")
print(f"  KMeans Parameters: {KMEANS_PARAMS}")
print(f"  Total Configurations: {len(PCA_COMPONENTS) * len(N_CLUSTERS)}")

# Store results
results = []
best_score = -1
best_k = None
best_pca = None
best_model = None
best_labels = None
best_X_pca = None
best_pca_model = None

print("\n" + "="*80)
print("RUNNING GRID SEARCH...")
print("="*80)

start_time_total = time.time()
config_count = 0
total_configs = len(PCA_COMPONENTS) * len(N_CLUSTERS)

# Grid search
for n_pca in PCA_COMPONENTS:
    print(f"\n--- PCA Components: {n_pca} ---")
    
    # Apply PCA
    pca = PCA(n_components=n_pca, random_state=42)
    X_pca = pca.fit_transform(X)
    explained_var = pca.explained_variance_ratio_.sum()
    
    print(f"Explained variance: {explained_var:.4f}")
    
    for k in N_CLUSTERS:
        config_count += 1
        start_time = time.time()
        
        # Train KMeans with optimized parameters
        kmeans = KMeans(n_clusters=k, **KMEANS_PARAMS)
        labels = kmeans.fit_predict(X_pca)
        
        # Evaluate - sample if dataset is large
        if len(X_pca) > 20000:
            indices = np.random.choice(len(X_pca), 20000, replace=False)
            X_sample = X_pca[indices]
            labels_sample = labels[indices]
            sil_score = silhouette_score(X_sample, labels_sample)
        else:
            sil_score = silhouette_score(X_pca, labels)
        
        dbi_score = davies_bouldin_score(X_pca, labels)
        ch_score = calinski_harabasz_score(X_pca, labels)
        
        elapsed = time.time() - start_time
        
        # Progress indicator
        progress = (config_count / total_configs) * 100
        print(f"[{progress:5.1f}%] PCA={n_pca:2d} | k={k:2d} -> Silhouette={sil_score:.6f} | DBI={dbi_score:.4f} | CH={ch_score:.1f} | Time={elapsed:.2f}s")
        
        # Store results
        results.append({
            'PCA_Components': n_pca,
            'K_Clusters': k,
            'Silhouette': sil_score,
            'DBI': dbi_score,
            'CH': ch_score,
            'Explained_Var': explained_var,
            'Time': elapsed
        })
        
        # Track best configuration
        if sil_score > best_score:
            best_score = sil_score
            best_k = k
            best_pca = n_pca
            best_model = kmeans
            best_labels = labels
            best_X_pca = X_pca.copy()
            best_pca_model = pca
            
            print(f"  ✓ NEW BEST! PCA={best_pca}, k={best_k}, Silhouette={best_score:.6f}")

total_elapsed = time.time() - start_time_total

print("\n" + "="*80)
print("GRID SEARCH COMPLETE")
print("="*80)
print(f"Total time: {total_elapsed/60:.2f} minutes")
print(f"Configurations tested: {config_count}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(f'{OUTPUT_DIR}/optimized_kmeans_pca_results.csv', index=False)
print(f"\nResults saved to: optimized_kmeans_pca_results.csv")

# Print best configuration
print("\n" + "="*80)
print("BEST CONFIGURATION FOUND")
print("="*80)
print(f"PCA Components: {best_pca}")
print(f"K Clusters: {best_k}")
print(f"Best Silhouette Score: {best_score:.6f}")
print(f"Davies-Bouldin Index: {results_df[results_df['Silhouette'] == best_score]['DBI'].values[0]:.4f}")
print(f"Calinski-Harabasz: {results_df[results_df['Silhouette'] == best_score]['CH'].values[0]:.1f}")
print(f"Explained Variance: {results_df[results_df['Silhouette'] == best_score]['Explained_Var'].values[0]:.4f}")

# Save best model and PCA
joblib.dump(best_model, f'{MODEL_DIR}/kmeans_optimized_best.pkl')
joblib.dump(best_pca_model, f'{MODEL_DIR}/pca_optimized_best.pkl')
print(f"\nBest model saved to: {MODEL_DIR}/kmeans_optimized_best.pkl")
print(f"Best PCA model saved to: {MODEL_DIR}/pca_optimized_best.pkl")

# Save cluster assignments
df_output = df.copy()
df_output['cluster_optimized'] = best_labels
df_output.to_csv(f'{OUTPUT_DIR}/cluster_assignments_optimized.csv', index=False)
print(f"Cluster assignments saved to: cluster_assignments_optimized.csv")

print(f"\nCluster distribution:")
print(pd.Series(best_labels).value_counts().sort_index())

# Visualize top configurations
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# 1. Heatmap of silhouette scores
pivot_sil = results_df.pivot(index='PCA_Components', columns='K_Clusters', values='Silhouette')

plt.figure(figsize=(12, 8))
sns.heatmap(pivot_sil, annot=True, fmt='.4f', cmap='YlGnBu', cbar_kws={'label': 'Silhouette Score'})
plt.title('Silhouette Score Heatmap: PCA Components × K Clusters', fontsize=14, fontweight='bold')
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('PCA Components', fontsize=12)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/silhouette_heatmap.png', dpi=300, bbox_inches='tight')
print("Saved: silhouette_heatmap.png")
plt.close()

# 2. PCA visualization of best clusters
if best_pca >= 2:
    df_viz = pd.DataFrame({
        'PC1': best_X_pca[:, 0],
        'PC2': best_X_pca[:, 1],
        'Cluster': best_labels
    })
    
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=df_viz,
        x='PC1',
        y='PC2',
        hue='Cluster',
        palette='tab10',
        s=30,
        alpha=0.6,
        edgecolor='none'
    )
    plt.title(f'Optimized K-Means Clusters (PCA={best_pca}, k={best_k}, Silhouette={best_score:.4f})',
              fontsize=14, fontweight='bold')
    plt.xlabel(f'PC1 ({best_pca_model.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
    plt.ylabel(f'PC2 ({best_pca_model.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
    plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/optimized_clusters_pca.png', dpi=300, bbox_inches='tight')
    print("Saved: optimized_clusters_pca.png")
    plt.close()

# 3. Top 10 configurations
print("\n" + "="*80)
print("TOP 10 CONFIGURATIONS BY SILHOUETTE SCORE")
print("="*80)
top_10 = results_df.nlargest(10, 'Silhouette')
print(top_10[['PCA_Components', 'K_Clusters', 'Silhouette', 'DBI', 'CH']].to_string(index=False))

# 4. Line plot showing silhouette vs k for each PCA
plt.figure(figsize=(14, 8))
for n_pca in PCA_COMPONENTS:
    subset = results_df[results_df['PCA_Components'] == n_pca]
    plt.plot(subset['K_Clusters'], subset['Silhouette'], marker='o', label=f'PCA={n_pca}', linewidth=2)

plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Silhouette Score', fontsize=12)
plt.title('Silhouette Score vs. Number of Clusters for Different PCA Components', fontsize=14, fontweight='bold')
plt.legend(title='PCA Components', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/silhouette_vs_k_by_pca.png', dpi=300, bbox_inches='tight')
print("Saved: silhouette_vs_k_by_pca.png")
plt.close()

print("\n" + "="*80)
print("OPTIMIZATION COMPLETE!")
print("="*80)
print(f"\nYour optimized model achieved a Silhouette Score of: {best_score:.6f}")
print(f"Configuration: PCA={best_pca} components, k={best_k} clusters")
print("\nFiles generated:")
print("  - optimized_kmeans_pca_results.csv (all results)")
print("  - cluster_assignments_optimized.csv (cluster labels)")
print("  - silhouette_heatmap.png")
print("  - optimized_clusters_pca.png")
print("  - silhouette_vs_k_by_pca.png")
print("  - models/kmeans_optimized_best.pkl")
print("  - models/pca_optimized_best.pkl")
