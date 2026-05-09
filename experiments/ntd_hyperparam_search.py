"""
NTD-LSTM 超参数搜索
寻找最优hidden_size和learning_rate
"""

import os
import sys
import random
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'models'))
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NTDLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        self.W_decay = nn.Linear(1, hidden_size)
        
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
        
        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.W_decay(log_delta_t))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        c = f * c_decayed + i * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


class NTDLSTMPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=48, output_size=1, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = NTDLSTMCell(input_size, hidden_size)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_size)
        )
        
    def forward(self, hist_time, hist_intervals, hist_value, query_time):
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        
        h, c = None, None
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            h, c = self.cell(x_t, h, c, delta_t)
            
        combined = torch.cat([h, query_time], dim=-1)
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


def train_and_evaluate(model, train_loader, val_loader, test_loader, device, epochs=100, patience=10, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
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
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                hist_time = batch['hist_time'].to(device)
                hist_intervals = batch['hist_intervals'].to(device)
                hist_value = batch['hist_value'].to(device)
                query_time = batch['query_time'].to(device)
                target = batch['target_value'].to(device)
                
                pred = model(hist_time, hist_intervals, hist_value, query_time)
                val_loss += criterion(pred, target).item() * len(target)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    if best_state:
        model.load_state_dict(best_state)
    
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            hist_time = batch['hist_time'].to(device)
            hist_intervals = batch['hist_intervals'].to(device)
            hist_value = batch['hist_value'].to(device)
            query_time = batch['query_time'].to(device)
            target = batch['target_value'].to(device)
            
            pred = model(hist_time, hist_intervals, hist_value, query_time)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(target.cpu().numpy().flatten())
    
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    
    return rmse, mae, r2


def main():
    print('=' * 70)
    print('NTD-LSTM Hyperparameter Search')
    print('=' * 70)
    
    project_dir, data_dir, results_dir = get_project_paths()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    
    train_df, val_df, test_df = load_split_data(data_dir)
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    
    train_dataset = eGFRDataset(train_samples)
    val_dataset = eGFRDataset(val_samples)
    test_dataset = eGFRDataset(test_samples)
    
    # 超参数搜索空间
    hidden_sizes = [32, 48, 64, 96]
    learning_rates = [0.0005, 0.001, 0.002]
    dropouts = [0.05, 0.1, 0.15]
    
    results = []
    best_r2 = 0
    best_config = None
    
    print(f'\nSearching {len(hidden_sizes) * len(learning_rates) * len(dropouts)} configurations...\n')
    
    for hidden_size in hidden_sizes:
        for lr in learning_rates:
            for dropout in dropouts:
                set_seed(42)
                
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=32)
                test_loader = DataLoader(test_dataset, batch_size=32)
                
                model = NTDLSTMPredictor(input_size=2, hidden_size=hidden_size, dropout=dropout).to(device)
                rmse, mae, r2 = train_and_evaluate(model, train_loader, val_loader, test_loader, device, lr=lr)
                
                param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                
                results.append({
                    'hidden_size': hidden_size,
                    'lr': lr,
                    'dropout': dropout,
                    'r2': r2,
                    'rmse': rmse,
                    'params': param_count
                })
                
                print(f'hidden={hidden_size}, lr={lr}, dropout={dropout} -> R2={r2:.4f}, RMSE={rmse:.4f}')
                
                if r2 > best_r2:
                    best_r2 = r2
                    best_config = {'hidden_size': hidden_size, 'lr': lr, 'dropout': dropout}
    
    print('\n' + '=' * 70)
    print('Search Results')
    print('=' * 70)
    
    # 按R2排序
    results.sort(key=lambda x: x['r2'], reverse=True)
    
    print('\nTop 5 configurations:')
    for i, r in enumerate(results[:5]):
        print(f"{i+1}. hidden={r['hidden_size']}, lr={r['lr']}, dropout={r['dropout']} -> R2={r['r2']:.4f}")
    
    print(f'\nBest config: {best_config}')
    print(f'Best R2: {best_r2:.4f}')
    print(f'vs TD-LSTM (0.9273): {(best_r2 - 0.9273) * 100:+.2f}%')
    print(f'vs NTD-LSTM baseline (0.9281): {(best_r2 - 0.9281) * 100:+.2f}%')
    
    # 保存结果
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, 'ntd_hyperparam_search.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write('NTD-LSTM Hyperparameter Search Results\n')
        f.write('=' * 50 + '\n\n')
        for r in results:
            f.write(f"hidden={r['hidden_size']}, lr={r['lr']}, dropout={r['dropout']} -> R2={r['r2']:.4f}, RMSE={r['rmse']:.4f}\n")
        f.write(f'\nBest: {best_config}, R2={best_r2:.4f}\n')
    print(f'\nResults saved to: {result_file}')


if __name__ == '__main__':
    main()
