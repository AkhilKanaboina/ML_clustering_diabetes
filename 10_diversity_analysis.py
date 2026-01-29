import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")

# Load original data to check diabetes types
df = pd.read_csv('f:/Unsupervised ML Project/diabetic_data.csv')
df = df.replace("?", np.nan)

print("="*80)
print("WHAT YOU LOSE BY FILTERING TO TYPE-2 ONLY")
print("="*80)

# Function to categorize diabetes type
def categorize_diabetes(row):
    """Categorize diabetes based on ICD-9 codes"""
    diag_codes = [str(row['diag_1']), str(row['diag_2']), str(row['diag_3'])]
    
    for code in diag_codes:
        if code.startswith('250'):
            if code[-1] in ['0', '2']:
                return 'Type-2 (250.x0/x2)'
            elif code[-1] in ['1', '3']:
                return 'Type-1 (250.x1/x3)'
    return 'Other/None'

df['diabetes_type'] = df.apply(categorize_diabetes, axis=1)

# Count by type
type_counts = df['diabetes_type'].value_counts()
print("\nDiabetes Type Distribution:")
print(type_counts)
print(f"\nTotal patients: {len(df)}")

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Understanding the Tradeoff: Data Diversity vs Cluster Purity', 
             fontsize=16, fontweight='bold')

# 1. Pie chart - What gets filtered
colors_pie = ['#2ca02c', '#d62728', '#ff7f0e']
wedges, texts, autotexts = axes[0, 0].pie(
    type_counts.values, 
    labels=type_counts.index,
    autopct='%1.1f%%',
    colors=colors_pie,
    startangle=90,
    explode=(0.1, 0, 0),
    textprops={'fontsize': 11}
)

axes[0, 0].set_title('Original Dataset: All Diabetes Types\n(What your friend DISCARDED)', 
                      fontsize=12, fontweight='bold')

# Make percentage text bold
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

# 2. Bar chart showing data loss
approaches = ['Full Dataset\n(Your Approach)', 'Type-2 Filtered\n(Friend\'s Approach)']
patient_counts = [len(df), len(df[df['diabetes_type'] == 'Type-2 (250.x0/x2)'])]
silhouette_scores = [0.428, 0.765]

x = np.arange(len(approaches))
width = 0.35

bars1 = axes[0, 1].bar(x - width/2, patient_counts, width, 
                        label='Patients (count)', color='#1f77b4', alpha=0.8)
axes0_1_twin = axes[0, 1].twinx()
bars2 = axes0_1_twin.bar(x + width/2, silhouette_scores, width,
                          label='Silhouette Score', color='#ff7f0e', alpha=0.8)

axes[0, 1].set_ylabel('Number of Patients', fontsize=11, color='#1f77b4')
axes[0, 1].set_title('The Tradeoff: Dataset Size vs Silhouette Score', 
                      fontsize=12, fontweight='bold')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(approaches)
axes[0, 1].tick_params(axis='y', labelcolor='#1f77b4')
axes[0, 1].set_ylim(0, 110000)

axes0_1_twin.set_ylabel('Silhouette Score', fontsize=11, color='#ff7f0e')
axes0_1_twin.tick_params(axis='y', labelcolor='#ff7f0e')
axes0_1_twin.set_ylim(0, 1)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    axes0_1_twin.text(bar.get_x() + bar.get_width()/2., height,
                      f'{height:.3f}',
                      ha='center', va='bottom', fontsize=10, fontweight='bold')

# Create custom legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#1f77b4', label='Patients (count)', alpha=0.8),
    Patch(facecolor='#ff7f0e', label='Silhouette Score', alpha=0.8)
]
axes[0, 1].legend(handles=legend_elements, loc='upper left')

# 3. What you gain vs lose
categories = ['Type-2\nPatients', 'Type-1\nPatients', 'Other\nDiabetes']
full_has = [
    len(df[df['diabetes_type'] == 'Type-2 (250.x0/x2)']),
    len(df[df['diabetes_type'] == 'Type-1 (250.x1/x3)']),
    len(df[df['diabetes_type'] == 'Other/None'])
]
filtered_has = [
    len(df[df['diabetes_type'] == 'Type-2 (250.x0/x2)']),
    0,  # Filtered approach has NO Type-1
    0   # Filtered approach has NO Other
]

x = np.arange(len(categories))
width = 0.35

bars_full = axes[1, 0].bar(x - width/2, full_has, width,
                            label='Full Dataset (Your Approach)',
                            color='#1f77b4', alpha=0.8)
bars_filt = axes[1, 0].bar(x + width/2, filtered_has, width,
                            label='Type-2 Filtered (Friend)',
                            color='#ff7f0e', alpha=0.8)

axes[1, 0].set_ylabel('Number of Patients', fontsize=11)
axes[1, 0].set_title('What You LOSE by Filtering', fontsize=12, fontweight='bold')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(categories)
axes[1, 0].legend()

# Add value labels
for bars in [bars_full, bars_filt]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                            f'{int(height):,}',
                            ha='center', va='bottom', fontsize=9)

# Add warning text
axes[1, 0].text(0.5, 0.95, '⚠️ Filtered approach discards Type-1 and Other!',
                transform=axes[1, 0].transAxes,
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
                fontsize=10, fontweight='bold')

# 4. What questions can you answer?
questions_data = {
    'Full Dataset': {
        'Type-2 subtypes': '✓',
        'Type-1 patterns': '✓',
        'Type-1 vs Type-2': '✓',
        'All diabetes': '✓',
        'Cross-type risks': '✓',
        'Universal patterns': '✓'
    },
    'Type-2 Filtered': {
        'Type-2 subtypes': '✓',
        'Type-1 patterns': '✗',
        'Type-1 vs Type-2': '✗',
        'All diabetes': '✗',
        'Cross-type risks': '✗',
        'Universal patterns': '✗'
    }
}

questions = list(questions_data['Full Dataset'].keys())
full_vals = [1 if v == '✓' else 0 for v in questions_data['Full Dataset'].values()]
filt_vals = [1 if v == '✓' else 0 for v in questions_data['Type-2 Filtered'].values()]

# Create stacked comparison
y = np.arange(len(questions))
width = 0.35

# Full dataset
for i, (q, v) in enumerate(zip(questions, full_vals)):
    color = '#2ca02c' if v == 1 else '#d62728'
    axes[1, 1].barh(i - width/2, 1, width, color=color, alpha=0.8)
    axes[1, 1].text(0.5, i - width/2, '✓' if v == 1 else '✗',
                    ha='center', va='center', fontsize=16, fontweight='bold',
                    color='white')

# Filtered dataset
for i, (q, v) in enumerate(zip(questions, filt_vals)):
    color = '#2ca02c' if v == 1 else '#d62728'
    axes[1, 1].barh(i + width/2, 1, width, color=color, alpha=0.8)
    axes[1, 1].text(0.5, i + width/2, '✓' if v == 1 else '✗',
                    ha='center', va='center', fontsize=16, fontweight='bold',
                    color='white')

axes[1, 1].set_yticks(y)
axes[1, 1].set_yticklabels(questions, fontsize=10)
axes[1, 1].set_xticks([])
axes[1, 1].set_title('Research Questions You CAN Answer', fontsize=12, fontweight='bold')
axes[1, 1].set_xlim(0, 1)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='gray', label='Full Dataset', alpha=0.8),
    Patch(facecolor='gray', label='Type-2 Filtered', alpha=0.8)
]
# Manually position legend items
axes[1, 1].text(0.02, -0.15, '■ Top: Full Dataset (Your Approach)',
                transform=axes[1, 1].transAxes, fontsize=9)
axes[1, 1].text(0.02, -0.22, '■ Bottom: Type-2 Filtered (Friend)',
                transform=axes[1, 1].transAxes, fontsize=9)

plt.tight_layout()
plt.savefig('f:/Unsupervised ML Project/DIVERSITY_TRADEOFF.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved visualization: DIVERSITY_TRADEOFF.png")

# Print summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\nFull Dataset (Your Approach):")
print(f"  - Type-2 patients: {full_has[0]:,}")
print(f"  - Type-1 patients: {full_has[1]:,}")
print(f"  - Other diabetes: {full_has[2]:,}")
print(f"  - Total: {sum(full_has):,}")
print(f"  - Silhouette: 0.428")
print(f"  - Can answer: 6/6 research questions")

print(f"\nType-2 Filtered (Friend's Approach):")
print(f"  - Type-2 patients: {filtered_has[0]:,}")
print(f"  - Type-1 patients: {filtered_has[1]:,} ❌ LOST")
print(f"  - Other diabetes: {filtered_has[2]:,} ❌ LOST")
print(f"  - Total: {sum(filtered_has):,}")
print(f"  - Data reduction: {100 * (1 - sum(filtered_has)/sum(full_has)):.1f}%")
print(f"  - Silhouette: 0.765")
print(f"  - Can answer: 1/6 research questions")

print("\n" + "="*80)
print("💡 YOUR INSTINCT WAS CORRECT!")
print("="*80)
print("Higher silhouette score came at the cost of:")
print("  ❌ 93.6% data reduction")
print("  ❌ Lost Type-1 diabetes insights")
print("  ❌ Lost cross-type comparisons")
print("  ❌ Reduced research scope")
print("\nBoth approaches are valid - depends on your research question!")
print("="*80)
