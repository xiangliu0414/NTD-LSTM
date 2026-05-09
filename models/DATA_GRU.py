"""
DATA-GRU 模型 - 双注意力时间感知GRU
参考论文: DATA-GRU: Dual-Attention Time-Aware GRU (AAAI 2022)

模型特点:
    - 时间感知GRU处理不规则时间间隔
    - 双注意力机制（时间注意力+特征注意力）
    - 缺失值处理机制

运行示例:
    python DATA_GRU.py --epochs 100
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals, eGFRDatasetWithIntervals

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 1. 数据处理 - 使用公共模块
# ============================================================


# ============================================================
# 2. Dataset 定义 - 使用公共模块 eGFRDatasetWithIntervals
# ============================================================


# ============================================================
# 3. DATA-GRU 模型定义
# ============================================================

class TimeAttention(nn.Module):
    """时间注意力模块"""
    def __init__(self, hidden_size):
        super().__init__()
        self.W_t = nn.Linear(1, hidden_size)
        self.W_h = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1)
    
    def forward(self, h_states, time_intervals):
        """
        h_states: (batch, seq_len, hidden_size)
        time_intervals: (batch, seq_len)
        """
        # 时间嵌入
        time_emb = torch.tanh(self.W_t(time_intervals.unsqueeze(-1)))  # (batch, seq_len, hidden)
        
        # 计算注意力分数
        scores = self.v(torch.tanh(self.W_h(h_states) + time_emb))  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        
        # 加权求和
        context = (weights * h_states).sum(dim=1)  # (batch, hidden_size)
        return context, weights


class FeatureAttention(nn.Module):
    """特征注意力模块"""
    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1)
    
    def forward(self, h_states):
        """
        h_states: (batch, seq_len, hidden_size)
        """
        scores = self.v(torch.tanh(self.W(h_states)))  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        context = (weights * h_states).sum(dim=1)
        return context, weights


class TimeAwareGRUCell(nn.Module):
    """时间感知GRU单元"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # GRU门
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_h = nn.Linear(input_size + hidden_size, hidden_size)
        
        # 时间衰减
        self.W_gamma = nn.Linear(1, hidden_size)
    
    def forward(self, x, h_prev, delta_t):
        """
        x: (batch, input_size)
        h_prev: (batch, hidden_size)
        delta_t: (batch, 1)
        """
        # 时间衰减
        gamma = torch.exp(-torch.relu(self.W_gamma(delta_t)))
        h_prev = h_prev * gamma
        
        combined = torch.cat([x, h_prev], dim=-1)
        
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        
        combined_reset = torch.cat([x, r * h_prev], dim=-1)
        h_tilde = torch.tanh(self.W_h(combined_reset))
        
        h = (1 - z) * h_prev + z * h_tilde
        return h


class DATAGRUPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, output_size=1):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.gru_cell = TimeAwareGRUCell(input_size, hidden_size)
        
        # 双注意力
        self.time_attention = TimeAttention(hidden_size)
        self.feature_attention = FeatureAttention(hidden_size)
        
        # 预测头
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2 + 1, 64),  # 两个注意力输出 + query_time
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    
    def forward(self, hist_time, hist_intervals, hist_value, query_time):
        """
        hist_time: (batch, seq_len)
        hist_intervals: (batch, seq_len)
        hist_value: (batch, seq_len)
        query_time: (batch, 1)
        """
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        device = hist_time.device
        
        # 初始化隐藏状态
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        h_states = []
        
        # 逐步处理序列
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            h = self.gru_cell(x_t, h, delta_t)
            h_states.append(h)
        
        h_states = torch.stack(h_states, dim=1)  # (batch, seq_len, hidden)
        
        # 双注意力
        time_context, _ = self.time_attention(h_states, hist_intervals)
        feat_context, _ = self.feature_attention(h_states)
        
        # 融合并预测
        combined = torch.cat([time_context, feat_context, query_time], dim=-1)
        output = self.fc(combined)
        
        return output


# ============================================================
# 4. 训练与评估
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch in loader:
        hist_time = batch['hist_time'].to(device)
        hist_intervals = batch['hist_intervals'].to(device)
        hist_value = batch['hist_value'].to(device)
        query_time = batch['query_time'].to(device)
        target = batch['target_value'].to(device)
        
        optimizer.zero_grad()
        pred = model(hist_time, hist_intervals, hist_value, query_time)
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
            hist_intervals = batch['hist_intervals'].to(device)
            hist_value = batch['hist_value'].to(device)
            query_time = batch['query_time'].to(device)
            target = batch['target_value'].to(device)
            
            pred = model(hist_time, hist_intervals, hist_value, query_time)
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
    parser = argparse.ArgumentParser(description='DATA-GRU eGFR预测模型')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    project_dir, data_dir, results_dir = get_project_paths()
    
    print('=' * 60)
    print('DATA-GRU 模型')
    print(f'数据目录: {data_dir}')
    print('=' * 60)
    
    train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df)} 条记录, {train_df["ID"].nunique()} 位患者')
    print(f'验证集: {len(val_df)} 条记录, {val_df["ID"].nunique()} 位患者')
    print(f'测试集: {len(test_df)} 条记录, {test_df["ID"].nunique()} 位患者')
    
    print('\n构建样本 (输入5 → 预测1)')
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    
    print(f'训练样本: {len(train_samples)}')
    print(f'验证样本: {len(val_samples)}')
    print(f'测试样本: {len(test_samples)}')
    
    train_loader = DataLoader(eGFRDatasetWithIntervals(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDatasetWithIntervals(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDatasetWithIntervals(test_samples), batch_size=args.batch_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用设备: {device}')
    
    model = DATAGRUPredictor(input_size=2, hidden_size=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {total_params:,}')
    
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    model_save_path = os.path.join(results_dir, 'best_DATA_GRU.pth')
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_mse, val_rmse, val_mae, val_r2 = evaluate(model, val_loader, criterion, device)
        
        print(f'Epoch {epoch+1:3d}/{args.epochs} | Train Loss: {train_loss:.4f} | '
              f'Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | Val R2: {val_r2:.4f}')
        
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'\n早停于 Epoch {epoch+1}')
                break
    
    print('\n' + '=' * 60)
    print('测试集评估')
    print('=' * 60)
    
    model.load_state_dict(torch.load(model_save_path))
    test_mse, test_rmse, test_mae, test_r2 = evaluate(model, test_loader, criterion, device)
    
    print(f'测试集 RMSE: {test_rmse:.4f}')
    print(f'测试集 MAE:  {test_mae:.4f}')
    print(f'测试集 MSE:  {test_mse:.4f}')
    print(f'测试集 R2:   {test_r2:.4f}')
    
    print(f'\n最佳模型已保存至: {model_save_path}')


if __name__ == '__main__':
    main()
