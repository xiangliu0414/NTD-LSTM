"""
GRU-D 模型 - 处理不规则采样和缺失值的GRU
参考论文: Recurrent Neural Networks for Multivariate Time Series with Missing Values (Che et al., 2018)

模型特点:
    - 时间衰减机制处理不规则间隔
    - 缺失值插补
    - 掩码机制

运行示例:
    python GRU_D.py --epochs 100
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from data_utils import get_project_paths, load_split_data, build_samples_with_mask, eGFRDatasetWithMask

import torch
import torch.nn as nn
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
# 2. Dataset 定义 - 使用公共模块 eGFRDatasetWithMask
# ============================================================


# ============================================================
# 3. GRU-D 模型定义
# ============================================================

class GRUDCell(nn.Module):
    """GRU-D单元：带有时间衰减的GRU"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # 衰减参数
        self.W_gamma_x = nn.Linear(1, input_size, bias=False)
        self.W_gamma_h = nn.Linear(1, hidden_size, bias=False)
        
        # GRU参数
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_h = nn.Linear(input_size + hidden_size, hidden_size)
        
        # 用于缺失值插补的参数
        self.W_x = nn.Linear(input_size, input_size, bias=False)
    
    def forward(self, x, h_prev, delta_t, mask, x_mean):
        """
        x: (batch, input_size) 当前输入
        h_prev: (batch, hidden_size) 上一时刻隐藏状态
        delta_t: (batch, 1) 时间间隔
        mask: (batch, input_size) 观测掩码
        x_mean: (batch, input_size) 均值（用于插补）
        """
        # 计算衰减率
        gamma_x = torch.exp(-torch.relu(self.W_gamma_x(delta_t)))  # (batch, input_size)
        gamma_h = torch.exp(-torch.relu(self.W_gamma_h(delta_t)))  # (batch, hidden_size)
        
        # 对隐藏状态进行衰减
        h_decay = gamma_h * h_prev
        
        # 对输入进行衰减和插补
        x_decay = gamma_x * x + (1 - gamma_x) * x_mean
        x_hat = mask * x + (1 - mask) * x_decay
        
        # 标准GRU计算
        combined = torch.cat([x_hat, h_decay], dim=-1)
        
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        
        combined_reset = torch.cat([x_hat, r * h_decay], dim=-1)
        h_tilde = torch.tanh(self.W_h(combined_reset))
        
        h = (1 - z) * h_decay + z * h_tilde
        
        return h


class GRUDPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, output_size=1):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        self.gru_d = GRUDCell(input_size, hidden_size)
        
        # 预测头
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, output_size)
        )
    
    def forward(self, hist_time, hist_intervals, hist_value, hist_mask, query_time):
        """
        hist_time: (batch, seq_len)
        hist_intervals: (batch, seq_len)
        hist_value: (batch, seq_len)
        hist_mask: (batch, seq_len)
        query_time: (batch, 1)
        """
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        device = hist_time.device
        
        # 计算均值（用于插补）
        x_mean = hist_value.mean(dim=1, keepdim=True).expand(-1, seq_len)
        
        # 初始化隐藏状态
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # 逐步处理序列
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)  # (batch, 2)
            delta_t = hist_intervals[:, t:t+1]  # (batch, 1)
            mask_t = hist_mask[:, t:t+1].expand(-1, self.input_size)  # (batch, input_size)
            x_mean_t = torch.stack([hist_time[:, t], x_mean[:, t]], dim=-1)  # (batch, 2)
            
            h = self.gru_d(x_t, h, delta_t, mask_t, x_mean_t)
        
        # 预测
        combined = torch.cat([h, query_time], dim=-1)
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
        hist_mask = batch['hist_mask'].to(device)
        query_time = batch['query_time'].to(device)
        target = batch['target_value'].to(device)
        
        optimizer.zero_grad()
        pred = model(hist_time, hist_intervals, hist_value, hist_mask, query_time)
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
            hist_mask = batch['hist_mask'].to(device)
            query_time = batch['query_time'].to(device)
            target = batch['target_value'].to(device)
            
            pred = model(hist_time, hist_intervals, hist_value, hist_mask, query_time)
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
    parser = argparse.ArgumentParser(description='GRU-D eGFR预测模型')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    project_dir, data_dir, results_dir = get_project_paths()
    
    print('=' * 60)
    print('GRU-D 模型')
    print(f'数据目录: {data_dir}')
    print('=' * 60)
    
    train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df)} 条记录, {train_df["ID"].nunique()} 位患者')
    print(f'验证集: {len(val_df)} 条记录, {val_df["ID"].nunique()} 位患者')
    print(f'测试集: {len(test_df)} 条记录, {test_df["ID"].nunique()} 位患者')
    
    print('\n构建样本 (输入5 → 预测1)')
    train_samples = build_samples_with_mask(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_mask(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_mask(test_df, input_len=5, pred_len=1)
    
    print(f'训练样本: {len(train_samples)}')
    print(f'验证样本: {len(val_samples)}')
    print(f'测试样本: {len(test_samples)}')
    
    train_loader = DataLoader(eGFRDatasetWithMask(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDatasetWithMask(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDatasetWithMask(test_samples), batch_size=args.batch_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用设备: {device}')
    
    model = GRUDPredictor(input_size=2, hidden_size=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {total_params:,}')
    
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    model_save_path = os.path.join(results_dir, 'best_GRU_D.pth')
    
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
