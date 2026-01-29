import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import os

# Configuration
INPUT_FILE = 'f:/Unsupervised ML Project/diabetic_data.csv'
OUTPUT_FILE = 'f:/Unsupervised ML Project/processed_data.csv'
SCALER_FILE = 'f:/Unsupervised ML Project/scaler.pkl'
META_FILE = 'f:/Unsupervised ML Project/metadata.pkl'

def map_age(age_str):
    if pd.isna(age_str): return np.nan
    age_str = age_str.replace('[', '').replace(')', '')
    parts = age_str.split('-')
    return (int(parts[0]) + int(parts[1])) / 2

def map_icd9(code):
    if pd.isna(code) or code == '?':
        return 'Other'
    try:
        # Handle codes starting with V or E
        if code.startswith('V') or code.startswith('E'):
            return 'Other'
        
        code_num = float(code)
        
        if 390 <= code_num <= 459 or code_num == 785:
            return 'Circulatory'
        elif 460 <= code_num <= 519 or code_num == 786:
            return 'Respiratory'
        elif 520 <= code_num <= 579 or code_num == 787:
            return 'Digestive'
        elif 250 <= code_num < 251:
            return 'Diabetes'
        elif 800 <= code_num <= 999:
            return 'Injury'
        elif 710 <= code_num <= 739:
            return 'Musculoskeletal'
        elif 580 <= code_num <= 629 or code_num == 788:
            return 'Genitourinary'
        elif 140 <= code_num <= 239:
            return 'Neoplasms'
        else:
            return 'Other'
    except:
        return 'Other'

def preprocess():
    print("Loading data...")
    df = pd.read_csv(INPUT_FILE)
    
    # 1. Drop high missing and ID columns
    cols_to_drop = ['weight', 'payer_code', 'medical_specialty', 'encounter_id', 'patient_nbr']
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # 2. Handle Missing Values (?)
    df = df.replace('?', np.nan)
    
    # Drop rows with missing gender or race (small %)
    df = df.dropna(subset=['gender', 'race'])
    df = df[df['gender'] != 'Unknown/Invalid']
    
    # 3. Feature Engineering
    
    # Age
    df['age_num'] = df['age'].apply(map_age)
    
    # Diagnoses
    for i in range(1, 4):
        df[f'diag_{i}_cat'] = df[f'diag_{i}'].apply(map_icd9)
    
    # Medications (Ordinal)
    # No=0, Steady=1, Up=2, Down=2 (Active change)
    med_mapping = {'No': 0, 'Steady': 1, 'Up': 2, 'Down': 2}
    med_cols = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 
                'glimepiride', 'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 
                'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 
                'tolazamide', 'examide', 'citoglipton', 'insulin', 
                'glyburide-metformin', 'glipizide-metformin', 
                'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
    
    for col in med_cols:
        if col in df.columns:
            df[col + '_ord'] = df[col].map(med_mapping)
    
    # A1C and Glucose
    # A1C: None=0, Norm=1, >7=2, >8=3
    a1c_map = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
    df['A1Cresult_ord'] = df['A1Cresult'].map(a1c_map)
    
    # Glucose: None=0, Norm=1, >200=2, >300=3
    glu_map = {'None': 0, 'Norm': 1, '>200': 2, '>300': 3}
    df['max_glu_serum_ord'] = df['max_glu_serum'].map(glu_map)
    
    # Change, DiabetesMed
    df['change_bin'] = df['change'].map({'No': 0, 'Ch': 1})
    df['diabetesMed_bin'] = df['diabetesMed'].map({'No': 0, 'Yes': 1})
    
    # 4. Select Features for Clustering
    # We want baseline characteristics.
    # Numerical: age_num, time_in_hospital, num_lab_procedures, num_procedures, num_medications, number_outpatient, number_emergency, number_inpatient, number_diagnoses
    # Categorical (to encode): race, gender, diag_1_cat, diag_2_cat, diag_3_cat, admission_type_id, discharge_disposition_id, admission_source_id
    # Ordinal: med_cols_ord, A1Cresult_ord, max_glu_serum_ord, change_bin, diabetesMed_bin
    
    num_cols = ['age_num', 'time_in_hospital', 'num_lab_procedures', 'num_procedures', 
                'num_medications', 'number_outpatient', 'number_emergency', 
                'number_inpatient', 'number_diagnoses']
    
    cat_cols = ['race', 'gender', 'diag_1_cat', 'diag_2_cat', 'diag_3_cat', 
                'admission_type_id', 'discharge_disposition_id', 'admission_source_id']
    
    ord_cols = [c + '_ord' for c in med_cols if c in df.columns] + \
               ['A1Cresult_ord', 'max_glu_serum_ord', 'change_bin', 'diabetesMed_bin']
    
    # Fill NaNs in ordinal columns (assuming NaN means None/No which is mapped to 0)
    df['A1Cresult_ord'] = df['A1Cresult_ord'].fillna(0)
    df['max_glu_serum_ord'] = df['max_glu_serum_ord'].fillna(0)
    
    # One-Hot Encode Categoricals
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # Identify final feature columns (exclude original unmapped cols and outcome 'readmitted')
    # All columns that are numeric now
    feature_cols = num_cols + ord_cols + [c for c in df_encoded.columns if c.startswith(tuple(cat_cols))]
    # Note: get_dummies changes names, so we need to grab them carefully.
    
    # Let's just grab all numeric columns that are not ID or Outcome
    exclude_cols = ['readmitted', 'encounter_id', 'patient_nbr', 'weight', 'payer_code', 'medical_specialty'] + \
                   ['age', 'diag_1', 'diag_2', 'diag_3', 'A1Cresult', 'max_glu_serum', 'change', 'diabetesMed'] + \
                   med_cols
    
    final_cols = [c for c in df_encoded.columns if c not in exclude_cols and df_encoded[c].dtype in [np.float64, np.int64, np.uint8, np.int32]]
    
    print(f"Final feature count: {len(final_cols)}")
    
    X = df_encoded[final_cols].copy()
    
    # Handle any remaining NaNs
    X = X.fillna(0) # Safe fallback for features
    
    # 5. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=final_cols)
    
    # Save processed data (Features + Readmitted for analysis)
    output_df = X_scaled_df.copy()
    output_df['readmitted'] = df['readmitted'].values # Keep outcome for profiling
    
    print(f"Saving processed data to {OUTPUT_FILE}...")
    output_df.to_csv(OUTPUT_FILE, index=False)
    
    # Save scaler and metadata
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
        
    metadata = {
        'feature_names': final_cols,
        'num_cols': num_cols,
        'cat_cols': cat_cols,
        'ord_cols': ord_cols
    }
    with open(META_FILE, 'wb') as f:
        pickle.dump(metadata, f)
        
    print("Preprocessing complete.")

if __name__ == "__main__":
    preprocess()
