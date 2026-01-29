import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load results
full_results = pd.read_csv('f:/Unsupervised ML Project/optimized_kmeans_pca_results.csv')
t2d_results = pd.read_csv('f:/Unsupervised ML Project/t2d_optimization_results.csv')

# Rename columns for consistency
full_results = full_results.rename(columns={'PCA_Components': 'PCA', 'K_Clusters': 'K'})

# Create comparison visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Clustering Performance Comparison:\nAll Diabetes vs Type-2 Only', 
             fontsize=16, fontweight='bold', y=0.995)

# 1. Heatmap - Full Dataset
pivot_full = full_results.pivot(index='PCA', columns='K', values='Silhouette')
sns.heatmap(pivot_full, annot=True, fmt='.3f', cmap='YlOrRd', 
            ax=axes[0, 0], cbar_kws={'label': 'Silhouette'}, 
            vmin=0, vmax=0.8)
axes[0, 0].set_title('All Diabetes Patients (n=99,492)\nBest: 0.428 (PCA=2, k=7)', 
                      fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Number of Clusters (k)')
axes[0, 0].set_ylabel('PCA Components')

# 2. Heatmap - Type-2 Only
pivot_t2d = t2d_results.pivot(index='PCA', columns='K', values='Silhouette')
sns.heatmap(pivot_t2d, annot=True, fmt='.3f', cmap='YlGnBu', 
            ax=axes[0, 1], cbar_kws={'label': 'Silhouette'},
            vmin=0, vmax=0.8)
axes[0, 1].set_title('Type-2 Diabetes Only (n=6,552)\nBest: 0.765 (PCA=2, k=8) ⭐', 
                      fontsize=12, fontweight='bold', color='darkgreen')
axes[0, 1].set_xlabel('Number of Clusters (k)')
axes[0, 1].set_ylabel('PCA Components')

# 3. Line plot comparison - PCA=2 (best for both)
full_pca2 = full_results[full_results['PCA'] == 2]
t2d_pca2 = t2d_results[t2d_results['PCA'] == 2]

axes[1, 0].plot(full_pca2['K'], full_pca2['Silhouette'], 
                marker='o', linewidth=2.5, markersize=8, 
                label='All Diabetes', color='#d62728')
axes[1, 0].plot(t2d_pca2['K'], t2d_pca2['Silhouette'], 
                marker='s', linewidth=2.5, markersize=8, 
                label='Type-2 Only', color='#2ca02c')

# Highlight best points
best_full_idx = full_pca2['Silhouette'].idxmax()
best_t2d_idx = t2d_pca2['Silhouette'].idxmax()
axes[1, 0].scatter(full_pca2.loc[best_full_idx, 'K'], 
                   full_pca2.loc[best_full_idx, 'Silhouette'],
                   s=200, c='red', marker='*', zorder=5, 
                   edgecolor='black', linewidth=1.5)
axes[1, 0].scatter(t2d_pca2.loc[best_t2d_idx, 'K'], 
                   t2d_pca2.loc[best_t2d_idx, 'Silhouette'],
                   s=200, c='green', marker='*', zorder=5, 
                   edgecolor='black', linewidth=1.5)

axes[1, 0].set_xlabel('Number of Clusters (k)', fontsize=11)
axes[1, 0].set_ylabel('Silhouette Score', fontsize=11)
axes[1, 0].set_title('Silhouette vs k (PCA=2)', fontsize=12, fontweight='bold')
axes[1, 0].legend(fontsize=10)
axes[1, 0].grid(alpha=0.3)
axes[1, 0].set_ylim(0, 0.85)

# 4. Bar chart - Best scores
comparison_data = pd.DataFrame({
    'Approach': ['Original\n(Elbow Method)', 'Optimized\n(Full Dataset)', 'Type-2 Filtered\n(Friend\'s Method)'],
    'Silhouette': [0.30, 0.428, 0.765],
    'Dataset Size': [99492, 99492, 6552]
})

colors = ['#ff7f0e', '#d62728', '#2ca02c']
bars = axes[1, 1].bar(comparison_data['Approach'], comparison_data['Silhouette'], 
                       color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, comparison_data['Silhouette'])):
    height = bar.get_height()
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=11)
    # Add dataset size below
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., -0.05,
                    f'n={comparison_data.loc[i, "Dataset Size"]:,}',
                    ha='center', va='top', fontsize=9, style='italic')

axes[1, 1].set_ylabel('Silhouette Score', fontsize=11)
axes[1, 1].set_title('Performance Comparison', fontsize=12, fontweight='bold')
axes[1, 1].set_ylim(0, 0.85)
axes[1, 1].axhline(y=0.758, color='green', linestyle='--', linewidth=2, 
                    label="Friend's Score (0.758)", alpha=0.7)
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('f:/Unsupervised ML Project/FINAL_COMPARISON.png', dpi=300, bbox_inches='tight')
print("✅ Saved comprehensive comparison: FINAL_COMPARISON.png")
plt.close()

# Create summary table
print("\n" + "="*80)
print("PERFORMANCE SUMMARY")
print("="*80)

summary = pd.DataFrame({
    'Approach': [
        'Original (Elbow Method)',
        'Optimized Grid Search (Full)',
        'Type-2 Filtered (Friend)',
        'Friend\'s Reported Score'
    ],
    'Dataset Size': [99492, 99492, 6552, '6,552 (assumed)'],
    'PCA': [2, 2, 2, 2],
    'k': [4, 7, 8, 8],
    'Silhouette': [0.30, 0.428, 0.765, 0.758],
    'Improvement': ['-', '+42.7%', '+155%', '+153%']
})

print(summary.to_string(index=False))
print("="*80)

# Key findings
print("\n🔍 KEY FINDINGS:")
print("1. Your friend filtered to Type-2 Diabetes patients only (ICD-9: 250.x0, 250.x2)")
print("2. This reduced dataset from 99,492 → 6,552 patients (93.6% reduction)")
print("3. More homogeneous population → Better cluster separation")
print("4. Your optimized model on Type-2 data: 0.765 (matches friend's 0.758!)")
print("\n✅ CONCLUSION: The 'secret' was data filtering, not algorithm tuning!")
print("="*80)
