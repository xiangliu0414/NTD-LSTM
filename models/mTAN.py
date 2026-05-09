"""
mTAN: Multi-Time Attention Networks (Shukla & Marlin, ICLR 2021)
"Multi-Time Attention Networks for Irregularly Sampled Time Series"

核心思想: 
- 使用连续时间注意力处理不规则采样
- 时间嵌入使用可学习的时间核
- 多头注意力聚合不同时间尺度的信息
"""

import os
import sys
import argparse
import random
import math
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'models'))
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TimeEmbedding(nn.Module):
    """可学习的时间嵌入 - 使用周期性核函数"""
    
    def __init__(self, embed_dim, num_frequencies=10):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies
        
        # 可学习的频率参数
        self.frequencies = nn.Parameter(torch.randn(num_frequencies) * 0.1)
        self.phases = nn.Parameter(torch.randn(num_frequencies) * 0.1)
        
        # 投影层
        self.proj = nn.Linear(num_frequencies * 2, embed_dim)
        
    def forward(self, t):
        """
        t: [batch, seq_len] 或 [batch, 1]
        returns: [batch, seq_len, embed_dim]
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        # 计算周期性特征
        t_expanded = t.unsqueeze(-1)  # [batch, seq, 1]
        freq_features = torch.sin(self.frequencies * t_expanded + self.phases)  # [batch, seq, num_freq]
        cos_features = torch.cos(self.frequencies * t_expanded + self.phases)
        
        # 拼接sin和cos特征
        time_features = torch.cat([freq_features, cos_features], dim=-1)  # [batch, seq, num_freq*2]
        
        return self.proj(time_features)


class MultiTimeAttention(nn.Module):
    """多时间注意力层"""
    
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.time_embed = TimeEmbedding(embed_dim)
        
        # Query, Key, Value投影
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.W_o = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, values, times, query_time):
        """
        values: [batch, seq_len, embed_dim] 值嵌入
        times: [batch, seq_len] 观测时间
        query_time: [batch, 1] 查询时间
        """
        batch_size, seq_len, _ = values.shape
        
        # 时间嵌入
        time_emb = self.time_embed(times)  # [batch, seq, embed]
        query_time_emb = self.time_embed(query_time)  # [batch, 1, embed]
        
        # 将时间信息融入值
        kv = values + time_emb
        q = query_time_emb
        
        # 多头注意力
        Q = self.W_q(q).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(kv).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(kv).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加权求和
        context = torch.matmul(attn_weights, V)  # [batch, heads, 1, head_dim]
        context = context.transpose(1, 2).contiguous().view(batch_size, 1, self.embed_dim)
        
        output = self.W_o(context)
        return self.layer_norm(output.squeeze(1))  # [batch, embed_dim]


class mTANPredictor(nn.Module):
    """mTAN预测模型"""
    
    def __init__(self, input_dim=1, hidden_dim=48, num_heads=4, num_layers=2, output_size=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 值嵌入
        self.value_embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 多层时间注意力
        self.attention_layers = nn.ModuleList([
            MultiTimeAttention(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + 1, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_size)
        )
        
    def forward(self, hist_time, hist_intervals, hist_value, query_time):
        batch_size, seq_len = hist_time.shape
        
        # 值嵌入
        value_emb = self.value_embed(hist_value.unsqueeze(-1))  # [batch, seq, hidden]
        
        # 多层时间注意力
        context = None
        for attn_layer in self.attention_layers:
            if context is None:
                context = attn_layer(value_emb, hist_time, query_time)
            else:
                # 残差连接
                context = context + attn_layer(value_emb, hist_time, query_time)
        
        # 预测
        combined = torch.cat([context, query_time], dim=-1)
        return self.fc(combined)


class eGFRDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'hist_time': torch.tensor(sample['hist_time'], dtype=torch.float32),
            'hist_intervals': torch.tensor(sample['hist_intervals'], dtype=torch.float32),
            'hist_value': torch.tensor(sample['hist_value'], dtype=torch.float32),
            'query_time': torch.tensor(sample['query_time'], dtype=torch.float32),
            'target_value': torch.tensor(sample['target_value'], dtype=torch.float32)
        }


def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in train_loader:
        hist_time = batch['hist_time'].to(device)
        hist_intervals = batch['hist_intervals'].to(device)
        hist_value = batch['hist_value'].to(device)
        query_time = batch['query_time'].to(device)
        target = batch['target_value'].to(device)
        
        optimizer.zero_grad()
        pred = model(hist_time, hist_intervals, hist_value, query_time)
        loss = criterion(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(target)
    return total_loss / len(train_loader.dataset)


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in data_loader:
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
    
    avg_loss = total_loss / len(data_loader.dataset)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    return avg_loss, rmse, mae, r2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_size', type=int, default=48)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    print('=' * 70)
    print('mTAN: Multi-Time Attention Networks (Shukla & Marlin, ICLR 2021)')
    print('=' * 70)
    
    project_dir, data_dir, results_dir = get_project_paths()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    
    # 加载数据
    train_df, val_df, test_df = load_split_data(data_dir)
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    
    print(f'Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}')
    
    train_dataset = eGFRDataset(train_samples)
    val_dataset = eGFRDataset(val_samples)
    test_dataset = eGFRDataset(test_samples)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    # 模型
    model = mTANPredictor(hidden_dim=args.hidden_size, num_heads=4, num_layers=2).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Parameters: {param_count}')
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # 训练
    print('\nTraining...')
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    best_state = None
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, _, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stop at Epoch {epoch}')
                break
    
    if best_state:
        model.load_state_dict(best_state)
    
    # 测试
    _, rmse, mae, r2 = evaluate(model, test_loader, criterion, device)
    mse = rmse ** 2
    
    print('\n' + '=' * 70)
    print('Test Results')
    print('=' * 70)
    print(f'RMSE: {rmse:.4f}')
    print(f'MAE:  {mae:.4f}')
    print(f'MSE:  {mse:.2f}')
    print(f'R2:   {r2:.4f}')
    print(f'Best Epoch: {best_epoch}')
    print(f'Params: {param_count}')
    
    print('\n' + '-' * 70)
    print('vs Baselines')
    print('-' * 70)
    print(f'vs TD-LSTM (R2=0.9273):  {(r2 - 0.9273) * 100:+.2f}%')
    print(f'vs NTD-LSTM (R2=0.9296): {(r2 - 0.9296) * 100:+.2f}%')
    
    # 保存结果
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, 'mtan_results.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f'mTAN Results (Shukla & Marlin, ICLR 2021)\n')
        f.write(f'RMSE: {rmse:.4f}\n')
        f.write(f'MAE: {mae:.4f}\n')
        f.write(f'R2: {r2:.4f}\n')
        f.write(f'Params: {param_count}\n')
    print(f'\nSaved to: {result_file}')


if __name__ == '__main__':
    main()
