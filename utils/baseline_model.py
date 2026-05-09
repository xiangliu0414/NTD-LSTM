"""
eGFR 时序预测基线模型 (Baseline Model)

功能:
    使用 LSTM 实现时序预测：输入5个历史时间点 + 查询时间间隔 → 预测1个eGFR值
    按患者ID划分训练/验证/测试集，确保同一患者数据只出现在一个集合

运行示例:
    cd d:\\2026\\202603\\time-data
    python baseline_model.py --file 2020-2021_egfr_data.csv --epochs 20

参数说明:
    --file      必须, 输入的CSV文件名 (如: 2020-2021_egfr_data.csv)
    --epochs    可选, 训练轮数 (默认: 100)
    --batch_size 可选, 批大小 (默认: 32)
    --lr        可选, 学习率 (默认: 0.001)
    --patience  可选, 早停耐心值 (默认: 10)

输出:
    - 各患者样本数统计
    - 训练/验证/测试集划分信息
    - 每轮训练的 Loss, RMSE, MAE, R2
    - 测试集最终评估指标
    - 保存最佳模型到 best_model.pth
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def set_seed(seed=42):
    """设置随机种子，保证结果可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ============================================================
# 1. 数据处理
# ============================================================

def load_and_preprocess(filepath):
    """
    加载CSV文件并按患者分组、按时间排序
    """
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    
    # 解析时间列（处理混合格式）
    df['结果出来时间'] = pd.to_datetime(df['结果出来时间'], format='mixed')
    
    # 按患者ID分组，按时间排序
    df = df.sort_values(['ID', '结果出来时间'])
    
    return df


def build_samples(df, input_len=5, pred_len=1):
    """
    构建样本：输入input_len个历史点，预测pred_len个未来点
    
    返回:
        samples: list of dict, 每个dict包含:
            - patient_id: 患者ID
            - hist_time: 历史时间间隔 (input_len,)
            - hist_value: 历史eGFR值 (input_len,)
            - query_time: 查询时间间隔 (pred_len,)
            - target_value: 目标eGFR值 (pred_len,)
        patient_sample_counts: dict, 每个患者的样本数
        patient_names: dict, 患者ID到姓名的映射
    """
    samples = []
    patient_sample_counts = {}
    patient_names = {}  # ID -> 姓名映射
    
    window_size = input_len + pred_len
    
    for patient_id, group in df.groupby('ID'):
        group = group.reset_index(drop=True)
        n_records = len(group)
        
        # 记录姓名
        patient_names[patient_id] = group['姓名'].iloc[0]
        
        if n_records < window_size:
            patient_sample_counts[patient_id] = 0
            continue
        
        count = 0
        for i in range(n_records - window_size + 1):
            window = group.iloc[i:i+window_size]
            
            # 计算时间间隔（相对于第一个时间点，单位：天）
            times = window['结果出来时间'].values
            base_time = times[0]
            time_deltas = [(pd.Timestamp(t) - pd.Timestamp(base_time)).days for t in times]
            
            # 历史部分
            hist_time = np.array(time_deltas[:input_len], dtype=np.float32)
            hist_value = window['eGFR'].values[:input_len].astype(np.float32)
            
            # 预测部分
            query_time = np.array(time_deltas[input_len:input_len+pred_len], dtype=np.float32)
            target_value = window['eGFR'].values[input_len:input_len+pred_len].astype(np.float32)
            
            samples.append({
                'patient_id': patient_id,
                'hist_time': hist_time,
                'hist_value': hist_value,
                'query_time': query_time,
                'target_value': target_value
            })
            count += 1
        
        patient_sample_counts[patient_id] = count
    
    return samples, patient_sample_counts, patient_names


def split_by_patient(samples, patient_ids, train_ratio=0.7, val_ratio=0.15):
    """
    按患者ID划分数据集
    """
    unique_patients = list(set(patient_ids))
    
    # 先分出测试集
    train_val_patients, test_patients = train_test_split(
        unique_patients, test_size=1-train_ratio-val_ratio, random_state=42
    )
    # 再从剩余中分出验证集
    train_patients, val_patients = train_test_split(
        train_val_patients, test_size=val_ratio/(train_ratio+val_ratio), random_state=42
    )
    
    train_patients = set(train_patients)
    val_patients = set(val_patients)
    test_patients = set(test_patients)
    
    train_samples = [s for s in samples if s['patient_id'] in train_patients]
    val_samples = [s for s in samples if s['patient_id'] in val_patients]
    test_samples = [s for s in samples if s['patient_id'] in test_patients]
    
    return train_samples, val_samples, test_samples, train_patients, val_patients, test_patients


# ============================================================
# 2. Dataset 定义
# ============================================================

class eGFRDataset(Dataset):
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


# ============================================================
# 3. 模型定义
# ============================================================

class LSTMPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, output_size=1):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,  # [time, value]
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        # 预测头：hidden_state + query_time → predicted_value
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 32),  # +1 for query_time
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    
    def forward(self, hist_time, hist_value, query_time):
        """
        hist_time: (batch, seq_len)
        hist_value: (batch, seq_len)
        query_time: (batch, 1)
        """
        # 拼接时间和值作为LSTM输入
        x = torch.stack([hist_time, hist_value], dim=-1)  # (batch, seq_len, 2)
        
        # LSTM编码
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers, batch, hidden)
        hidden = h_n[-1]  # 取最后一层 (batch, hidden)
        
        # 拼接query_time
        combined = torch.cat([hidden, query_time], dim=-1)  # (batch, hidden+1)
        
        # 预测
        pred = self.fc(combined)  # (batch, 1)
        
        return pred


# ============================================================
# 4. 训练与评估
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch in loader:
        hist_time = batch['hist_time'].to(device)
        hist_value = batch['hist_value'].to(device)
        query_time = batch['query_time'].to(device)
        target = batch['target_value'].to(device)
        
        optimizer.zero_grad()
        pred = model(hist_time, hist_value, query_time)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(target)
    
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in loader:
            hist_time = batch['hist_time'].to(device)
            hist_value = batch['hist_value'].to(device)
            query_time = batch['query_time'].to(device)
            target = batch['target_value'].to(device)
            
            pred = model(hist_time, hist_value, query_time)
            loss = criterion(pred, target)
            
            total_loss += loss.item() * len(target)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(target.cpu().numpy().flatten())
    
    mse = total_loss / len(loader.dataset)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(np.array(all_preds) - np.array(all_targets)))
    r2 = r2_score(all_targets, all_preds)
    
    return mse, rmse, mae, r2


# ============================================================
# 5. 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='eGFR 时序预测基线模型')
    parser.add_argument('--file', type=str, required=True, help='输入的CSV文件名')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 处理文件路径：如果是绝对路径直接使用，否则相对于当前工作目录
    if os.path.isabs(args.file):
        filepath = args.file
    else:
        filepath = os.path.abspath(args.file)  # 相对于当前工作目录
    
    print('=' * 60)
    print(f'加载数据: {args.file}')
    print('=' * 60)
    
    # 1. 加载数据
    df = load_and_preprocess(filepath)
    print(f'总记录数: {len(df)}')
    print(f'患者总数: {df["ID"].nunique()}')
    
    # 2. 构建样本
    print('\n' + '=' * 60)
    print('构建样本 (输入5 → 预测1)')
    print('=' * 60)
    
    samples, patient_sample_counts, patient_names = build_samples(df, input_len=5, pred_len=1)
    
    # 打印每个患者的样本数（先收集再一次性打印，避免与训练输出交织）
    patient_info_lines = []
    for pid, count in sorted(patient_sample_counts.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            name = patient_names.get(pid, str(pid))
            patient_info_lines.append(f'  {name}: {count} 个样本')
    
    print('\n各患者样本数:')
    print('\n'.join(patient_info_lines))
    
    # 统计无法构建样本的患者
    zero_count = sum(1 for c in patient_sample_counts.values() if c == 0)
    if zero_count > 0:
        print(f'\n警告: {zero_count} 名患者记录不足6条，无法构建样本')
    
    print(f'\n总样本数: {len(samples)}')
    
    # 3. 划分数据集
    print('\n' + '=' * 60)
    print('划分数据集 (按患者)')
    print('=' * 60)
    
    patient_ids = [s['patient_id'] for s in samples]
    train_samples, val_samples, test_samples, train_p, val_p, test_p = split_by_patient(samples, patient_ids)
    
    print(f'训练集: {len(train_p)} 患者, {len(train_samples)} 样本')
    print(f'验证集: {len(val_p)} 患者, {len(val_samples)} 样本')
    print(f'测试集: {len(test_p)} 患者, {len(test_samples)} 样本')
    
    # 4. 创建DataLoader
    train_loader = DataLoader(eGFRDataset(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDataset(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDataset(test_samples), batch_size=args.batch_size)
    
    # 5. 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用设备: {device}')
    
    model = LSTMPredictor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # 6. 训练
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_mse, val_rmse, val_mae, val_r2 = evaluate(model, val_loader, criterion, device)
        
        print(f'Epoch {epoch+1:3d}/{args.epochs} | Train Loss: {train_loss:.4f} | '
              f'Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | Val R2: {val_r2:.4f}')
        
        # 早停检查
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), os.path.join(script_dir, 'best_model.pth'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'\n早停于 Epoch {epoch+1}')
                break
    
    # 7. 测试
    print('\n' + '=' * 60)
    print('测试集评估')
    print('=' * 60)
    
    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(script_dir, 'best_model.pth')))
    test_mse, test_rmse, test_mae, test_r2 = evaluate(model, test_loader, criterion, device)
    
    print(f'测试集 RMSE: {test_rmse:.4f}')
    print(f'测试集 MAE:  {test_mae:.4f}')
    print(f'测试集 MSE:  {test_mse:.4f}')
    print(f'测试集 R2:   {test_r2:.4f}')
    
    print('\n' + '=' * 60)
    print('完成!')
    print('=' * 60)


if __name__ == '__main__':
    main()
