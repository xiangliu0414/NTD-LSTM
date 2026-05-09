"""
eGFR数据预处理脚本
- 合并所有CSV文件
- 深度清洗时间列
- 计算术后相对天数
- 提取术前特征
- 分离术后数据用于建模
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

# Configuration
DATA_DIR = r'd:/pycharm/py_projects/A_shenyizhi/data'
OUTPUT_DIR = r'd:/pycharm/py_projects/A_shenyizhi/data/processed'
FILES = ['2010-2014_egfr_data.csv','2014-2017_egfr_data.csv','2018-2019_egfr_data.csv',
         '2020-2021_egfr_data.csv','2022_egfr_data.csv','2023_egfr_data.csv']

def clean_and_parse_time(value):
    """Clean and parse time string, handling hidden characters"""
    if pd.isna(value):
        return pd.NaT
    
    s = str(value).strip()
    # Remove non-printable characters
    s = re.sub(r'[^\x20-\x7E\u4e00-\u9fff/:-]', '', s)
    
    try:
        return pd.to_datetime(s)
    except:
        return pd.NaT

def load_and_merge_data():
    """Load all CSV files and merge"""
    print("Loading data files...")
    all_dfs = []
    
    for f in FILES:
        filepath = os.path.join(DATA_DIR, f)
        df = pd.read_csv(filepath, encoding='utf-8-sig')
        df['source_file'] = f
        all_dfs.append(df)
        print(f"  {f}: {len(df)} records")
    
    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"Total: {len(df_all)} records")
    return df_all

def parse_time_columns(df):
    """Parse and clean time columns"""
    print("\nParsing time columns...")
    
    df['surgery_dt'] = df['手术时间'].apply(clean_and_parse_time)
    df['result_dt'] = df['结果出来时间'].apply(clean_and_parse_time)
    
    # Calculate days relative to surgery
    df['days_post_surgery'] = (df['result_dt'] - df['surgery_dt']).dt.total_seconds() / 86400
    
    valid = df['days_post_surgery'].notna().sum()
    print(f"  Valid time records: {valid} ({valid/len(df)*100:.1f}%)")
    
    return df

def extract_pre_surgery_features(df):
    """Extract pre-surgery eGFR as static features"""
    print("\nExtracting pre-surgery features...")
    
    pre_mask = df['days_post_surgery'] < 0
    pre_df = df[pre_mask]
    
    if len(pre_df) == 0:
        print("  No pre-surgery records found")
        return pd.DataFrame(columns=['ID', 'pre_egfr_mean', 'pre_egfr_min', 'pre_egfr_last', 'pre_record_count'])
    
    pre_features = pre_df.groupby('ID').agg({
        'eGFR': ['mean', 'min', 'last', 'count'],
        '肌酐(Cr)': ['mean', 'last']
    }).reset_index()
    
    pre_features.columns = ['ID', 'pre_egfr_mean', 'pre_egfr_min', 'pre_egfr_last', 
                           'pre_record_count', 'pre_cr_mean', 'pre_cr_last']
    
    print(f"  Patients with pre-surgery data: {len(pre_features)}")
    print(f"  Pre-surgery records: {len(pre_df)}")
    
    return pre_features

def prepare_post_surgery_data(df, pre_features):
    """Prepare post-surgery data for modeling"""
    print("\nPreparing post-surgery data...")
    
    # Filter post-surgery records
    post_mask = df['days_post_surgery'] >= 0
    df_post = df[post_mask].copy()
    
    print(f"  Post-surgery records: {len(df_post)}")
    
    # Merge pre-surgery features
    df_post = df_post.merge(pre_features, on='ID', how='left')
    
    # Fill missing pre-surgery features
    df_post['has_pre_data'] = df_post['pre_egfr_mean'].notna().astype(int)
    df_post['pre_egfr_mean'].fillna(0, inplace=True)
    df_post['pre_egfr_min'].fillna(0, inplace=True)
    df_post['pre_egfr_last'].fillna(0, inplace=True)
    df_post['pre_record_count'].fillna(0, inplace=True)
    df_post['pre_cr_mean'].fillna(0, inplace=True)
    df_post['pre_cr_last'].fillna(0, inplace=True)
    
    # Extract static features
    df_post['age'] = df_post['年龄']
    df_post['gender'] = (df_post['性别'] == '男').astype(int)  # 1=male, 0=female
    
    return df_post

def generate_statistics(df_all, df_post, pre_features):
    """Generate and print statistics"""
    print("\n" + "="*60)
    print("FINAL STATISTICS")
    print("="*60)
    
    print(f"\n1. Overall:")
    print(f"   Total records: {len(df_all)}")
    print(f"   Total patients: {df_all['ID'].nunique()}")
    
    print(f"\n2. Pre-surgery:")
    print(f"   Records: {(df_all['days_post_surgery'] < 0).sum()}")
    print(f"   Patients with pre-surgery data: {len(pre_features)}")
    
    print(f"\n3. Post-surgery (for modeling):")
    print(f"   Records: {len(df_post)}")
    print(f"   Patients: {df_post['ID'].nunique()}")
    print(f"   Avg records per patient: {len(df_post) / df_post['ID'].nunique():.1f}")
    
    print(f"\n4. eGFR statistics (post-surgery):")
    print(f"   Mean: {df_post['eGFR'].mean():.1f}")
    print(f"   Std: {df_post['eGFR'].std():.1f}")
    print(f"   Range: {df_post['eGFR'].min():.1f} - {df_post['eGFR'].max():.1f}")
    
    print(f"\n5. Time span (post-surgery):")
    print(f"   Days range: {df_post['days_post_surgery'].min():.1f} - {df_post['days_post_surgery'].max():.1f}")
    print(f"   Mean: {df_post['days_post_surgery'].mean():.1f} days")

def save_processed_data(df_all, df_post, pre_features):
    """Save processed data"""
    print("\n" + "="*60)
    print("SAVING PROCESSED DATA")
    print("="*60)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save all data with parsed time
    all_path = os.path.join(OUTPUT_DIR, 'all_data_with_time.csv')
    df_all.to_csv(all_path, index=False, encoding='utf-8-sig')
    print(f"  Saved: {all_path}")
    
    # Save post-surgery data for modeling
    post_path = os.path.join(OUTPUT_DIR, 'post_surgery_data.csv')
    df_post.to_csv(post_path, index=False, encoding='utf-8-sig')
    print(f"  Saved: {post_path}")
    
    # Save pre-surgery features
    pre_path = os.path.join(OUTPUT_DIR, 'pre_surgery_features.csv')
    pre_features.to_csv(pre_path, index=False, encoding='utf-8-sig')
    print(f"  Saved: {pre_path}")
    
    # Save patient-level summary
    patient_summary = df_post.groupby('ID').agg({
        'eGFR': ['mean', 'std', 'min', 'max', 'first', 'last', 'count'],
        'days_post_surgery': ['min', 'max'],
        'age': 'first',
        'gender': 'first',
        'has_pre_data': 'first',
        'pre_egfr_mean': 'first'
    }).reset_index()
    patient_summary.columns = ['ID', 'egfr_mean', 'egfr_std', 'egfr_min', 'egfr_max', 
                               'egfr_first', 'egfr_last', 'record_count',
                               'first_day', 'last_day', 'age', 'gender', 
                               'has_pre_data', 'pre_egfr_mean']
    
    patient_path = os.path.join(OUTPUT_DIR, 'patient_summary.csv')
    patient_summary.to_csv(patient_path, index=False, encoding='utf-8-sig')
    print(f"  Saved: {patient_path}")

def main():
    print("="*60)
    print("eGFR DATA PREPROCESSING")
    print("="*60)
    
    # Load data
    df_all = load_and_merge_data()
    
    # Parse time
    df_all = parse_time_columns(df_all)
    
    # Extract pre-surgery features
    pre_features = extract_pre_surgery_features(df_all)
    
    # Prepare post-surgery data
    df_post = prepare_post_surgery_data(df_all, pre_features)
    
    # Statistics
    generate_statistics(df_all, df_post, pre_features)
    
    # Save
    save_processed_data(df_all, df_post, pre_features)
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)

if __name__ == '__main__':
    main()
