"""
COMPLETE PROJECT RETHINK: Match Friend's Preprocessing Pipeline
================================================================
Key insight: Friend filtered for Type-2 Diabetes patients only,
creating a more homogeneous subset with better cluster separation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

pd.set_option('display.max_columns', None)

print("="*80)
print("COMPLETE PIPELINE RETHINK - MATCHING FRIEND'S APPROACH")
print("="*80)

# =========================================================
# 1. Load Dataset
# =========================================================
INPUT_FILE = 'f:/Unsupervised ML Project/diabetic_data.csv'
OUTPUT_DIR = 'f:/Unsupervised ML Project'

print("\nLoading data...")
df = pd.read_csv(INPUT_FILE)
print(f"Original Shape: {df.shape}")

# =========================================================
# 2. Replace '?' with NaN
# =========================================================
df = df.replace("?", np.nan)

# =========================================================
# 3. Drop columns with very high missing values
# =========================================================
cols_to_drop = ['weight', 'payer_code', 'medical_specialty']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# =========================================================
# 4. Fill missing race values
# =========================================================
df['race'] = df['race'].fillna("Unknown")

# =========================================================
# 5. **KEY DIFFERENCE**: Filter Type-2 Diabetes Only
# =========================================================
print("\n" + "="*80)
print("FILTERING FOR TYPE-2 DIABETES PATIENTS (Like Friend's Code)")
print("="*80)

def is_t2d(code):
    """Check if ICD-9 code represents Type-2 Diabetes (250.x0 or 250.x2)"""
    if pd.isna(code): 
        return False
    code_str = str(code)
    if code_str.startswith("250") and len(code_str) >= 5:
        last_digit = code_str[-1]
        if last_digit in ["0", "2"]:
            return True
    return False

# Filter patients with T2D in any diagnosis
df_t2d = df[
    df['diag_1'].apply(is_t2d) |
    df['diag_2'].apply(is_t2d) |
    df['diag_3'].apply(is_t2d)
].copy()

print(f"After Filtering Type-2 Diabetes: {df_t2d.shape}")
print(f"Patients filtered out: {df.shape[0] - df_t2d.shape[0]}")
print(f"Percentage retained: {100 * df_t2d.shape[0] / df.shape[0]:.1f}%")

# =========================================================
# 6. Encode Age Groups (Simplified - Friend's Approach)
# =========================================================
age_map = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95
}
df_t2d['age'] = df_t2d['age'].map(age_map)

# =========================================================
# 7. Encode Gender
# =========================================================
df_t2d['gender'] = df_t2d['gender'].map({"Male": 1, "Female": 0})
df_t2d = df_t2d.dropna(subset=['gender'])  # Remove unknown gender

# =========================================================
# 8. Encode A1C and Glucose (Simplified)
# =========================================================
a1c_map = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
glu_map = {'None': 0, 'Norm': 1, '>200': 2, '>300': 3}

df_t2d['A1Cresult'] = df_t2d['A1Cresult'].map(a1c_map).fillna(0)
df_t2d['max_glu_serum'] = df_t2d['max_glu_serum'].map(glu_map).fillna(0)

# =========================================================
# 9. Process Medication Columns (Simplified)
# =========================================================
all_possible_meds = [
    'metformin','repaglinide','nateglinide','chlorpropamide',
    'glimepiride','acetohexamide','glipizide','glyburide',
    'tolbutamide','pioglitazone','rosiglitazone','acarbose',
    'miglitol','troglitazone','tolazamide','insulin',
    'glyburide-metformin','glipizide-metformin',
    'glimepiride-pioglitazone','metformin-rosiglitazone',
    'metformin-pioglitazone'
]

med_cols = [c for c in all_possible_meds if c in df_t2d.columns]

# Encode meds → 0 (No) / 1 (Yes/change)
for col in med_cols:
    df_t2d[col] = df_t2d[col].apply(lambda x: 0 if x == "No" else 1)

# Total meds used
df_t2d['total_meds_used'] = df_t2d[med_cols].sum(axis=1)

# =========================================================
# 10. Select Numeric Columns for Clustering
# =========================================================
numeric_cols = [
    'time_in_hospital','num_lab_procedures','num_medications',
    'number_outpatient','number_emergency','number_inpatient'
]

numeric_cols = [c for c in numeric_cols if c in df_t2d.columns]

# =========================================================
# 11. Scale Numeric Columns
# =========================================================
scaler = StandardScaler()
df_t2d[numeric_cols] = scaler.fit_transform(df_t2d[numeric_cols])

# =========================================================
# 12. Drop Irrelevant Columns
# =========================================================
drop_cols_final = [
    'encounter_id','patient_nbr',
    'admission_type_id','discharge_disposition_id','admission_source_id',
    'diag_1', 'diag_2', 'diag_3', 'race'  # Drop categorical that aren't encoded
]

df_clean = df_t2d.drop(columns=[c for c in drop_cols_final if c in df_t2d.columns])

# =========================================================
# 13. Keep Only Numeric Columns
# =========================================================
df_cluster = df_clean.select_dtypes(include=[np.number])

# Remove any NaN
df_cluster = df_cluster.fillna(0)

print(f"\n{'='*80}")
print(f"Final Clustering Dataset")
print(f"{'='*80}")
print(f"Shape: {df_cluster.shape}")
print(f"Features: {list(df_cluster.columns)}")

# Save this preprocessed data
df_cluster.to_csv(f'{OUTPUT_DIR}/processed_data_t2d.csv', index=False)
print(f"\nSaved preprocessed T2D data to: processed_data_t2d.csv")

# =========================================================
# 14. OPTIMIZED GRID SEARCH (Friend's Approach)
# =========================================================
print("\n" + "="*80)
print("RUNNING OPTIMIZED GRID SEARCH")
print("="*80)

best_score = -1
best_k = None
best_pca = None
best_model = None
best_pca_model = None
best_labels = None
best_X_pca = None

results = []

for n_pca in range(2, 11):
    print(f"\n--- PCA Components: {n_pca} ---")
    pca = PCA(n_components=n_pca)
    X_pca = pca.fit_transform(df_cluster)
    
    for k in range(2, 11):
        kmeans = KMeans(
            n_clusters=k,
            init='k-means++', 
            max_iter=600, 
            n_init=50,
            random_state=42
        )
        labels = kmeans.fit_predict(X_pca)
        
        # Silhouette score (sample if large)
        if len(X_pca) > 20000:
            indices = np.random.choice(len(X_pca), 20000, replace=False)
            score = silhouette_score(X_pca[indices], labels[indices])
        else:
            score = silhouette_score(X_pca, labels)
        
        print(f"PCA={n_pca} | k={k} -> Silhouette={score:.6f}")
        
        results.append({
            'PCA': n_pca,
            'K': k,
            'Silhouette': score
        })
        
        if score > best_score:
            best_score = score
            best_k = k
            best_pca = n_pca
            best_model = kmeans
            best_pca_model = pca
            best_labels = labels
            best_X_pca = X_pca
            print(f"  ✓ NEW BEST!")

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"PCA Components: {best_pca}")
print(f"k Clusters: {best_k}")
print(f"Best Silhouette Score: {best_score:.6f}")
print("="*80)

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(f'{OUTPUT_DIR}/t2d_optimization_results.csv', index=False)

# Save models
joblib.dump(best_model, f'{OUTPUT_DIR}/models/kmeans_t2d_best.pkl')
joblib.dump(best_pca_model, f'{OUTPUT_DIR}/models/pca_t2d_best.pkl')

# Save cluster assignments
df_cluster['cluster'] = best_labels
df_cluster.to_csv(f'{OUTPUT_DIR}/cluster_assignments_t2d.csv', index=False)

print(f"\nCluster distribution:")
print(pd.Series(best_labels).value_counts().sort_index())

# =========================================================
# 15. VISUALIZATION
# =========================================================
print("\nGenerating visualizations...")

# Heatmap
pivot = results_df.pivot(index='PCA', columns='K', values='Silhouette')
plt.figure(figsize=(12, 8))
sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlGnBu')
plt.title('Type-2 Diabetes Clustering: Silhouette Scores', fontsize=14, fontweight='bold')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('PCA Components')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/t2d_silhouette_heatmap.png', dpi=300)
print("Saved: t2d_silhouette_heatmap.png")
plt.close()

# PCA scatter plot
df_pca = pd.DataFrame({
    'PC1': best_X_pca[:, 0],
    'PC2': best_X_pca[:, 1],
    'cluster': best_labels
})

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=df_pca,
    x='PC1', y='PC2',
    hue='cluster',
    palette='tab10',
    s=30,
    alpha=0.6
)
plt.title(f'T2D Clusters: PCA={best_pca}, k={best_k}, Silhouette={best_score:.4f}',
          fontsize=14, fontweight='bold')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Cluster')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/t2d_clusters_pca.png', dpi=300)
print("Saved: t2d_clusters_pca.png")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print("\nKey Insights:")
print(f"1. Type-2 Diabetes filtering reduced dataset")
print(f"2. More homogeneous patient population should yield better cluster separation")
print(f"3. Best configuration: PCA={best_pca}, k={best_k}")
print(f"4. Achieved Silhouette Score: {best_score:.6f}")
print("\nCompare this to your friend's score of 0.758!")
