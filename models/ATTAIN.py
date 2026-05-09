"""
ATTAIN: Attention-based Time-Aware LSTM Networks (Zhang et al., IJCAI 2019)
"Attention-based Time-Aware LSTM Networks for Disease Progression Modeling"

核心思想: 结合T-LSTM的时间感知和注意力机制
1. 使用时间衰减调整细胞状态
2. 添加时间注意力机制关注重要时间点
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


class ATTAINCell(nn.Module):
    """
    ATTAIN Cell (Zhang et al., IJCAI 2019)
    结合时间感知和时间注意力
    """
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        # 标准LSTM门
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        
        # 时间衰减 (类似T-LSTM)
        self.W_decomp = nn.Linear(hidden_size, hidden_size)
        
        # 时间注意力 (ATTAIN特有)
        self.W_time_attn = nn.Linear(1, hidden_size)
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.constant_(self.W_f.bias, 1.0)
        
    def forward(self, x, h_prev, c_prev, delta_t):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # 时间衰减函数
        g = 1.0 / torch.log(torch.e + delta_t)
        
        # 子空间分解 (T-LSTM方式)
        c_short = torch.tanh(self.W_decomp(c_prev))
        c_long = c_prev - c_short
        c_short_adjusted = c_short * g
        c_star = c_long + c_short_adjusted
        
        # 时间注意力权重 (ATTAIN特有)
        time_attn = torch.sigmoid(self.W_time_attn(delta_t))
        
        # 标准LSTM计算
        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        # 应用时间注意力
        c = f * c_star + i * c_tilde * time_attn
        h = o * torch.tanh(c)
        
        return h, c


class ATTAINPredictor(nn.Module):
    """ATTAIN预测模型 (带序列注意力)"""
    
    def __init__(self, input_size=2, hidden_size=48, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = ATTAINCell(input_size, hidden_size)
        
        # 序列级注意力
        self.attn_W = nn.Linear(hidden_size, hidden_size)
        self.attn_v = nn.Linear(hidden_size, 1, bias=False)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_size)
        )
        
    def forward(self, hist_time, hist_intervals, hist_value, query_time):
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        device = hist_time.device
        
        # 收集所有隐藏状态
        hidden_states = []
        h, c = None, None
        
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            h, c = self.cell(x_t, h, c, delta_t)
            hidden_states.append(h)
        
        # 堆叠隐藏状态 [batch, seq_len, hidden]
        hidden_states = torch.stack(hidden_states, dim=1)
        
        # 序列注意力
        attn_scores = self.attn_v(torch.tanh(self.attn_W(hidden_states)))  # [batch, seq_len, 1]
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights * hidden_states, dim=1)  # [batch, hidden]
        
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
    print('ATTAIN: Attention-based Time-Aware LSTM (Zhang et al., IJCAI 2019)')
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
    
    # 模型 (与TD-LSTM/NTD-LSTM相同的hidden_size=48)
    model = ATTAINPredictor(input_size=2, hidden_size=args.hidden_size).to(device)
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
    print(f'vs NTD-LSTM (R2=0.9281): {(r2 - 0.9281) * 100:+.2f}%')
    
    # 保存结果
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, 'attain_results.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f'ATTAIN Results (Zhang et al., IJCAI 2019)\n')
        f.write(f'RMSE: {rmse:.4f}\n')
        f.write(f'MAE: {mae:.4f}\n')
        f.write(f'R2: {r2:.4f}\n')
        f.write(f'Params: {param_count}\n')
    print(f'\nSaved to: {result_file}')


if __name__ == '__main__':
    main()
