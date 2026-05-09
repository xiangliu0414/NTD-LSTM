"""
数据集划分脚本
- 按患者进行分层划分
- 保持各集合分布一致
- 生成训练/验证/测试集
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

# Configuration
DATA_DIR = r'd:/pycharm/py_projects/A_shenyizhi/data/processed'
OUTPUT_DIR = r'd:/pycharm/py_projects/A_shenyizhi/data/splits'

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42


def load_data():
    """Load processed post-surgery data"""
    print("Loading data...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'post_surgery_data.csv'), encoding='utf-8-sig')
    print(f"  Total records: {len(df)}")
    print(f"  Total patients: {df['ID'].nunique()}")
    return df


def create_patient_features(df):
    """Create patient-level features for stratification"""
    print("\nCreating patient features for stratification...")
    
    patient_features = df.groupby('ID').agg({
        'eGFR': ['mean', 'std', 'count'],
        'age': 'first',
        'gender': 'first',
        'has_pre_data': 'first',
        'days_post_surgery': 'max'
    }).reset_index()
    
    patient_features.columns = ['ID', 'egfr_mean', 'egfr_std', 'record_count', 
                                'age', 'gender', 'has_pre_data', 'followup_days']
    
    # Create stratification groups (simplified to avoid sparse strata)
    patient_features['age_group'] = pd.cut(
        patient_features['age'], 
        bins=[0, 40, 100], 
        labels=['young', 'old']
    )
    
    patient_features['egfr_group'] = pd.cut(
        patient_features['egfr_mean'], 
        bins=[0, 40, 300], 
        labels=['low', 'high']
    )
    
    # Combined stratification label (simplified: gender + age_group)
    patient_features['stratum'] = (
        patient_features['gender'].astype(str) + '_' + 
        patient_features['age_group'].astype(str)
    )
    
    # Check minimum stratum size
    stratum_counts = patient_features['stratum'].value_counts()
    print(f"  Patients: {len(patient_features)}")
    print(f"  Strata count: {patient_features['stratum'].nunique()}")
    print(f"  Stratum sizes: min={stratum_counts.min()}, max={stratum_counts.max()}")
    
    return patient_features


def stratified_split(patient_features, test_size=TEST_RATIO, val_size=VAL_RATIO, random_state=RANDOM_STATE):
    """Perform stratified split by patient"""
    print(f"\nSplitting data (train={TRAIN_RATIO}, val={VAL_RATIO}, test={TEST_RATIO})...")
    
    # First split: train+val vs test
    train_val_ids, test_ids = train_test_split(
        patient_features['ID'],
        test_size=test_size,
        stratify=patient_features['stratum'],
        random_state=random_state
    )
    
    # Second split: train vs val
    train_val_features = patient_features[patient_features['ID'].isin(train_val_ids)]
    val_ratio_adjusted = val_size / (1 - test_size)
    
    train_ids, val_ids = train_test_split(
        train_val_features['ID'],
        test_size=val_ratio_adjusted,
        stratify=train_val_features['stratum'],
        random_state=random_state
    )
    
    print(f"  Train patients: {len(train_ids)}")
    print(f"  Val patients: {len(val_ids)}")
    print(f"  Test patients: {len(test_ids)}")
    
    return train_ids.tolist(), val_ids.tolist(), test_ids.tolist()


def verify_split(df, patient_features, train_ids, val_ids, test_ids):
    """Verify split quality"""
    print("\n" + "="*60)
    print("SPLIT VERIFICATION")
    print("="*60)
    
    # 1. No overlap check
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)
    
    assert len(train_set & val_set) == 0, "Train/Val overlap!"
    assert len(train_set & test_set) == 0, "Train/Test overlap!"
    assert len(val_set & test_set) == 0, "Val/Test overlap!"
    print("[OK] No patient overlap between sets")
    
    # 2. Coverage check
    all_ids = train_set | val_set | test_set
    assert all_ids == set(patient_features['ID']), "Some patients missing!"
    print("[OK] All patients assigned")
    
    # 3. Distribution comparison
    print("\n3. Distribution comparison:")
    print(f"{'Metric':<25} {'Train':>10} {'Val':>10} {'Test':>10} {'Overall':>10}")
    print("-"*65)
    
    for name, ids in [('Train', train_ids), ('Val', val_ids), ('Test', test_ids)]:
        pf = patient_features[patient_features['ID'].isin(ids)]
        subset_df = df[df['ID'].isin(ids)]
        
        if name == 'Train':
            train_stats = {
                'male_ratio': pf['gender'].mean(),
                'age_mean': pf['age'].mean(),
                'egfr_mean': pf['egfr_mean'].mean(),
                'has_pre_ratio': pf['has_pre_data'].mean(),
                'records': len(subset_df)
            }
        elif name == 'Val':
            val_stats = {
                'male_ratio': pf['gender'].mean(),
                'age_mean': pf['age'].mean(),
                'egfr_mean': pf['egfr_mean'].mean(),
                'has_pre_ratio': pf['has_pre_data'].mean(),
                'records': len(subset_df)
            }
        else:
            test_stats = {
                'male_ratio': pf['gender'].mean(),
                'age_mean': pf['age'].mean(),
                'egfr_mean': pf['egfr_mean'].mean(),
                'has_pre_ratio': pf['has_pre_data'].mean(),
                'records': len(subset_df)
            }
    
    overall_pf = patient_features
    overall_stats = {
        'male_ratio': overall_pf['gender'].mean(),
        'age_mean': overall_pf['age'].mean(),
        'egfr_mean': overall_pf['egfr_mean'].mean(),
        'has_pre_ratio': overall_pf['has_pre_data'].mean(),
        'records': len(df)
    }
    
    print(f"{'Patients':<25} {len(train_ids):>10} {len(val_ids):>10} {len(test_ids):>10} {len(patient_features):>10}")
    print(f"{'Records':<25} {train_stats['records']:>10} {val_stats['records']:>10} {test_stats['records']:>10} {overall_stats['records']:>10}")
    print(f"{'Male ratio':<25} {train_stats['male_ratio']:>10.1%} {val_stats['male_ratio']:>10.1%} {test_stats['male_ratio']:>10.1%} {overall_stats['male_ratio']:>10.1%}")
    print(f"{'Age mean':<25} {train_stats['age_mean']:>10.1f} {val_stats['age_mean']:>10.1f} {test_stats['age_mean']:>10.1f} {overall_stats['age_mean']:>10.1f}")
    print(f"{'eGFR mean':<25} {train_stats['egfr_mean']:>10.1f} {val_stats['egfr_mean']:>10.1f} {test_stats['egfr_mean']:>10.1f} {overall_stats['egfr_mean']:>10.1f}")
    print(f"{'Has pre-surgery data':<25} {train_stats['has_pre_ratio']:>10.1%} {val_stats['has_pre_ratio']:>10.1%} {test_stats['has_pre_ratio']:>10.1%} {overall_stats['has_pre_ratio']:>10.1%}")
    
    print("\n[OK] Distribution verification complete")


def save_splits(df, train_ids, val_ids, test_ids):
    """Save split datasets"""
    print("\n" + "="*60)
    print("SAVING SPLIT DATASETS")
    print("="*60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Split dataframes
    train_df = df[df['ID'].isin(train_ids)].copy()
    val_df = df[df['ID'].isin(val_ids)].copy()
    test_df = df[df['ID'].isin(test_ids)].copy()
    
    # Save datasets
    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    val_path = os.path.join(OUTPUT_DIR, 'val.csv')
    test_path = os.path.join(OUTPUT_DIR, 'test.csv')
    
    train_df.to_csv(train_path, index=False, encoding='utf-8-sig')
    val_df.to_csv(val_path, index=False, encoding='utf-8-sig')
    test_df.to_csv(test_path, index=False, encoding='utf-8-sig')
    
    print(f"  Saved: {train_path} ({len(train_df)} records)")
    print(f"  Saved: {val_path} ({len(val_df)} records)")
    print(f"  Saved: {test_path} ({len(test_df)} records)")
    
    # Save patient ID lists
    split_info = pd.DataFrame({
        'ID': train_ids + val_ids + test_ids,
        'split': ['train'] * len(train_ids) + ['val'] * len(val_ids) + ['test'] * len(test_ids)
    })
    split_info_path = os.path.join(OUTPUT_DIR, 'split_info.csv')
    split_info.to_csv(split_info_path, index=False)
    print(f"  Saved: {split_info_path}")
    
    # Save summary
    summary = {
        'split': ['train', 'val', 'test', 'total'],
        'patients': [len(train_ids), len(val_ids), len(test_ids), len(train_ids)+len(val_ids)+len(test_ids)],
        'records': [len(train_df), len(val_df), len(test_df), len(train_df)+len(val_df)+len(test_df)],
        'ratio': [TRAIN_RATIO, VAL_RATIO, TEST_RATIO, 1.0]
    }
    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(OUTPUT_DIR, 'split_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved: {summary_path}")


def main():
    print("="*60)
    print("DATASET SPLITTING")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Create patient features
    patient_features = create_patient_features(df)
    
    # Perform stratified split
    train_ids, val_ids, test_ids = stratified_split(patient_features)
    
    # Verify split
    verify_split(df, patient_features, train_ids, val_ids, test_ids)
    
    # Save splits
    save_splits(df, train_ids, val_ids, test_ids)
    
    print("\n" + "="*60)
    print("DATASET SPLITTING COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
