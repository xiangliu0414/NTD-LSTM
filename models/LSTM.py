"""
LSTM (Long Short-Term Memory) 模型 - eGFR时序预测

功能:
    使用自定义LSTM实现时序预测：输入5个历史时间点 + 查询时间间隔 → 预测1个eGFR值
    使用 data/sh/ 目录下已划分好的 train.csv, val.csv, test.csv

运行示例:
    python LSTM.py --epochs 100
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from data_utils import get_project_paths, load_split_data, build_samples_basic, eGFRDatasetBasic


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class MYLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(MYLSTM, self).__init__()
        self.hidden_size = hidden_size

        # 16个可训练参数，用8个Linear层实现
        self.fc_ii = nn.Linear(input_size, hidden_size)
        self.fc_hi = nn.Linear(hidden_size, hidden_size)

        self.fc_if = nn.Linear(input_size, hidden_size)
        self.fc_hf = nn.Linear(hidden_size, hidden_size)

        self.fc_ig = nn.Linear(input_size, hidden_size)
        self.fc_hg = nn.Linear(hidden_size, hidden_size)

        self.fc_io = nn.Linear(input_size, hidden_size)
        self.fc_ho = nn.Linear(hidden_size, hidden_size)

    def forward(self, din, h0=None, c0=None):
        L, N, Hin = din.shape
        device = din.device
        if h0 is None:
            h0 = torch.zeros(1, N, self.hidden_size, device=device)
        if c0 is None:
            c0 = torch.zeros(1, N, self.hidden_size, device=device)
        out = torch.zeros(L, N, self.hidden_size, device=device)
        for i in range(L):
            sdin = din[i:i + 1, :, :]  # 1, 16, 10
            It = torch.sigmoid(self.fc_ii(sdin) + self.fc_hi(h0))
            Ft = torch.sigmoid(self.fc_if(sdin) + self.fc_hf(h0))
            Gt = torch.tanh(self.fc_ig(sdin) + self.fc_hg(h0))
            Ot = torch.sigmoid(self.fc_io(sdin) + self.fc_ho(h0))
            c0 = Ft*c0 + It*Gt
            h0 = Ot*torch.tanh(c0)
            out[i:i + 1, :, :] = h0
        return out, (h0, c0)


class LSTMPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, output_size=1):
        super().__init__()
        self.lstm = MYLSTM(input_size, hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
    
    def forward(self, hist_time, hist_value, query_time):
        x = torch.stack([hist_time, hist_value], dim=-1)
        x = x.permute(1, 0, 2)
        _, (h_n, _) = self.lstm(x)
        hidden = h_n.squeeze(0)
        combined = torch.cat([hidden, query_time], dim=-1)
        return self.fc(combined)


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
    all_preds, all_targets = [], []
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


def main():
    parser = argparse.ArgumentParser(description='LSTM eGFR预测')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    project_dir, data_dir, results_dir = get_project_paths()
    
    print('=' * 60)
    print('LSTM 模型')
    print(f'数据目录: {data_dir}')
    print('=' * 60)
    
    train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df)} 条记录, {train_df["ID"].nunique()} 位患者')
    print(f'验证集: {len(val_df)} 条记录, {val_df["ID"].nunique()} 位患者')
    print(f'测试集: {len(test_df)} 条记录, {test_df["ID"].nunique()} 位患者')
    
    print(f'\n构建样本 (输入5 → 预测1)')
    train_samples = build_samples_basic(train_df)
    val_samples = build_samples_basic(val_df)
    test_samples = build_samples_basic(test_df)
    print(f'训练样本: {len(train_samples)}')
    print(f'验证样本: {len(val_samples)}')
    print(f'测试样本: {len(test_samples)}')
    
    train_loader = DataLoader(eGFRDatasetBasic(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDatasetBasic(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDatasetBasic(test_samples), batch_size=args.batch_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用设备: {device}')
    
    model = LSTMPredictor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {total_params:,}')
    
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    model_save_path = os.path.join(results_dir, 'best_LSTM.pth')
    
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
