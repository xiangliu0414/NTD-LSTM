"""
公共数据加载模块 - 支持 data/sh/ (私有) 和 data/mimic/ (MIMIC-IV) 数据集
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def get_project_paths(dataset='sh'):
    """获取项目路径
    
    Args:
        dataset: 'sh' (私有数据) 或 'mimic' (MIMIC-IV)
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data', dataset)
    results_dir = os.path.join(project_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    return project_dir, data_dir, results_dir


def load_split_data(data_dir):
    """
    加载已划分的数据集 (自动检测私有/MIMIC格式)
    
    Args:
        data_dir: data/sh/ 或 data/mimic/ 目录路径
    
    Returns:
        train_df, val_df, test_df: 三个DataFrame，统一列名为 ID, 结果出来时间, eGFR
    """
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'), encoding='utf-8-sig')
    val_df = pd.read_csv(os.path.join(data_dir, 'val.csv'), encoding='utf-8-sig')
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'), encoding='utf-8-sig')
    
    # 自动检测MIMIC格式并转换列名
    is_mimic = 'patient_id' in train_df.columns
    
    for df in [train_df, val_df, test_df]:
        if is_mimic:
            df.rename(columns={'patient_id': 'ID', 'date': '结果出来时间'}, inplace=True)
        df['结果出来时间'] = pd.to_datetime(df['结果出来时间'], format='mixed')
        df.sort_values(['ID', '结果出来时间'], inplace=True)
    
    return train_df, val_df, test_df


def load_mimic_data(data_dir, max_patients=None, seed=42):
    """
    加载MIMIC数据集，可选采样患者子集
    
    Args:
        data_dir: data/mimic/ 目录路径
        max_patients: 每个split最大患者数 (None=全部)
        seed: 随机种子
    
    Returns:
        train_df, val_df, test_df
    """
    train_df, val_df, test_df = load_split_data(data_dir)
    
    if max_patients is not None:
        rng = np.random.RandomState(seed)
        for i, df in enumerate([train_df, val_df, test_df]):
            all_ids = df['ID'].unique()
            if len(all_ids) > max_patients:
                sampled_ids = rng.choice(all_ids, max_patients, replace=False)
                if i == 0:
                    train_df = df[df['ID'].isin(sampled_ids)].copy()
                elif i == 1:
                    val_df = df[df['ID'].isin(sampled_ids)].copy()
                else:
                    test_df = df[df['ID'].isin(sampled_ids)].copy()
    
    return train_df, val_df, test_df


def build_samples_basic(df, input_len=5, pred_len=1):
    """
    构建基本样本（仅hist_time, hist_value, query_time, target_value）
    适用于: CKD_TF, Deep_kidney, Hi_BEHRT, IMV_LSTM, Informer, Seq2Seq_RNN, TFT
    """
    samples = []
    window_size = input_len + pred_len
    
    for patient_id, group in df.groupby('ID'):
        group = group.reset_index(drop=True)
        n_records = len(group)
        
        if n_records < window_size:
            continue
        
        for i in range(n_records - window_size + 1):
            window = group.iloc[i:i+window_size]
            times = window['结果出来时间'].values
            base_time = times[0]
            time_deltas = [(pd.Timestamp(t) - pd.Timestamp(base_time)).days for t in times]
            
            hist_time = np.array(time_deltas[:input_len], dtype=np.float32)
            hist_value = window['eGFR'].values[:input_len].astype(np.float32)
            query_time = np.array(time_deltas[input_len:input_len+pred_len], dtype=np.float32)
            target_value = window['eGFR'].values[input_len:input_len+pred_len].astype(np.float32)
            
            samples.append({
                'patient_id': patient_id,
                'hist_time': hist_time,
                'hist_value': hist_value,
                'query_time': query_time,
                'target_value': target_value
            })
    
    return samples


def build_samples_with_intervals(df, input_len=5, pred_len=1):
    """
    构建带时间间隔的样本（增加hist_intervals）
    适用于: DATA_GRU, TD_LSTM
    """
    samples = []
    window_size = input_len + pred_len
    
    for patient_id, group in df.groupby('ID'):
        group = group.reset_index(drop=True)
        n_records = len(group)
        
        if n_records < window_size:
            continue
        
        for i in range(n_records - window_size + 1):
            window = group.iloc[i:i+window_size]
            times = window['结果出来时间'].values
            base_time = times[0]
            time_deltas = [(pd.Timestamp(t) - pd.Timestamp(base_time)).days for t in times]
            time_intervals = [0] + [time_deltas[j] - time_deltas[j-1] for j in range(1, len(time_deltas))]
            
            hist_time = np.array(time_deltas[:input_len], dtype=np.float32)
            hist_intervals = np.array(time_intervals[:input_len], dtype=np.float32)
            hist_value = window['eGFR'].values[:input_len].astype(np.float32)
            query_time = np.array(time_deltas[input_len:input_len+pred_len], dtype=np.float32)
            target_value = window['eGFR'].values[input_len:input_len+pred_len].astype(np.float32)
            
            samples.append({
                'patient_id': patient_id,
                'hist_time': hist_time,
                'hist_intervals': hist_intervals,
                'hist_value': hist_value,
                'query_time': query_time,
                'target_value': target_value
            })
    
    return samples


def build_samples_with_mask(df, input_len=5, pred_len=1):
    """
    构建带掩码的样本（增加hist_intervals和hist_mask）
    适用于: GRU_D
    """
    samples = []
    window_size = input_len + pred_len
    
    for patient_id, group in df.groupby('ID'):
        group = group.reset_index(drop=True)
        n_records = len(group)
        
        if n_records < window_size:
            continue
        
        for i in range(n_records - window_size + 1):
            window = group.iloc[i:i+window_size]
            times = window['结果出来时间'].values
            base_time = times[0]
            time_deltas = [(pd.Timestamp(t) - pd.Timestamp(base_time)).days for t in times]
            time_intervals = [0] + [time_deltas[j] - time_deltas[j-1] for j in range(1, len(time_deltas))]
            
            hist_time = np.array(time_deltas[:input_len], dtype=np.float32)
            hist_intervals = np.array(time_intervals[:input_len], dtype=np.float32)
            hist_value = window['eGFR'].values[:input_len].astype(np.float32)
            hist_mask = np.ones(input_len, dtype=np.float32)
            query_time = np.array(time_deltas[input_len:input_len+pred_len], dtype=np.float32)
            target_value = window['eGFR'].values[input_len:input_len+pred_len].astype(np.float32)
            
            samples.append({
                'patient_id': patient_id,
                'hist_time': hist_time,
                'hist_intervals': hist_intervals,
                'hist_value': hist_value,
                'hist_mask': hist_mask,
                'query_time': query_time,
                'target_value': target_value
            })
    
    return samples


class eGFRDatasetBasic(Dataset):
    """基本数据集类"""
    def __init__(self, samples):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'hist_time': torch.tensor(s['hist_time']),
            'hist_value': torch.tensor(s['hist_value']),
            'query_time': torch.tensor(s['query_time']),
            'target_value': torch.tensor(s['target_value'])
        }


class eGFRDatasetWithIntervals(Dataset):
    """带时间间隔的数据集类"""
    def __init__(self, samples):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'hist_time': torch.tensor(s['hist_time']),
            'hist_intervals': torch.tensor(s['hist_intervals']),
            'hist_value': torch.tensor(s['hist_value']),
            'query_time': torch.tensor(s['query_time']),
            'target_value': torch.tensor(s['target_value'])
        }


class eGFRDatasetWithMask(Dataset):
    """带掩码的数据集类"""
    def __init__(self, samples):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'hist_time': torch.tensor(s['hist_time']),
            'hist_intervals': torch.tensor(s['hist_intervals']),
            'hist_value': torch.tensor(s['hist_value']),
            'hist_mask': torch.tensor(s['hist_mask']),
            'query_time': torch.tensor(s['query_time']),
            'target_value': torch.tensor(s['target_value'])
        }
