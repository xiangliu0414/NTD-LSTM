"""
SeFT: Set Functions for Time Series (Horn et al., NeurIPS 2020)
"Set Functions for Time Series"

核心思想: 将不规则时间序列视为集合，使用集合函数处理
- 每个观测是(时间, 值)的元组
- 使用注意力机制聚合
- 置换不变性
"""

import os
import sys
import argparse
import random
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


class SeFTEncoder(nn.Module):
    """SeFT编码器: 将(time, value)对编码为向量"""
    
    def __init__(self, input_dim=2, hidden_dim=48, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 时间编码
        self.time_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 值编码
        self.value_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 融合层
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # 自注意力
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, times, values):
        """
        times: [batch, seq_len]
        values: [batch, seq_len]
        """
        batch_size, seq_len = times.shape
        
        # 编码时间和值
        time_emb = self.time_encoder(times.unsqueeze(-1))  # [batch, seq, hidden]
        value_emb = self.value_encoder(values.unsqueeze(-1))  # [batch, seq, hidden]
        
        # 融合
        combined = torch.cat([time_emb, value_emb], dim=-1)
        embeddings = self.fusion(combined)  # [batch, seq, hidden]
        
        # 自注意力
        attn_out, _ = self.self_attn(embeddings, embeddings, embeddings)
        embeddings = self.layer_norm(embeddings + attn_out)
        
        return embeddings


class SeFTAggregator(nn.Module):
    """SeFT聚合器: 使用注意力加权聚合"""
    
    def __init__(self, hidden_dim=48):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, embeddings):
        """
        embeddings: [batch, seq_len, hidden]
        returns: [batch, hidden]
        """
        # 计算注意力权重
        attn_scores = self.attention(embeddings)  # [batch, seq, 1]
        attn_weights = F.softmax(attn_scores, dim=1)
        
        # 加权求和
        context = torch.sum(attn_weights * embeddings, dim=1)  # [batch, hidden]
        return context


class SeFTPredictor(nn.Module):
    """SeFT预测模型"""
    
    def __init__(self, hidden_dim=48, num_heads=4, output_size=1):
        super().__init__()
        self.encoder = SeFTEncoder(hidden_dim=hidden_dim, num_heads=num_heads)
        self.aggregator = SeFTAggregator(hidden_dim=hidden_dim)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + 1, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_size)
        )
        
    def forward(self, hist_time, hist_intervals, hist_value, query_time):
        # 编码历史序列
        embeddings = self.encoder(hist_time, hist_value)
        
        # 聚合
        context = self.aggregator(embeddings)
        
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
    print('SeFT: Set Functions for Time Series (Horn et al., NeurIPS 2020)')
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
    model = SeFTPredictor(hidden_dim=args.hidden_size, num_heads=4).to(device)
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
    result_file = os.path.join(results_dir, 'seft_results.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f'SeFT Results (Horn et al., NeurIPS 2020)\n')
        f.write(f'RMSE: {rmse:.4f}\n')
        f.write(f'MAE: {mae:.4f}\n')
        f.write(f'R2: {r2:.4f}\n')
        f.write(f'Params: {param_count}\n')
    print(f'\nSaved to: {result_file}')


if __name__ == '__main__':
    main()
