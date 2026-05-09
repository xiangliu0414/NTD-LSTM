"""
TFT (Temporal Fusion Transformer) 模型 - 多尺度时间融合+可解释预测
参考论文: Temporal Fusion Transformers for Multi-horizon Forecasting (arXiv 2022)

模型特点:
    - 变量选择网络
    - 门控残差网络
    - 时间自注意力
    - 多尺度时间特征融合

运行示例:
    python TFT.py --epochs 100
"""

import os
import argparse
import random
import math
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from data_utils import get_project_paths, load_split_data, build_samples_basic, eGFRDatasetBasic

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
# 2. Dataset 定义 - 使用公共模块 eGFRDatasetBasic
# ============================================================


# ============================================================
# 3. TFT 模型定义
# ============================================================

class GatedLinearUnit(nn.Module):
    """门控线性单元"""
    def __init__(self, input_size, hidden_size, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.dropout(torch.sigmoid(self.fc1(x)) * self.fc2(x))


class GatedResidualNetwork(nn.Module):
    """门控残差网络"""
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1, context_size=None):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.context_size = context_size
        
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU()
        
        if context_size is not None:
            self.fc_context = nn.Linear(context_size, hidden_size, bias=False)
        
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.glu = GatedLinearUnit(output_size, output_size, dropout)
        self.layer_norm = nn.LayerNorm(output_size)
        
        if input_size != output_size:
            self.skip = nn.Linear(input_size, output_size)
        else:
            self.skip = None
    
    def forward(self, x, context=None):
        residual = x if self.skip is None else self.skip(x)
        
        hidden = self.fc1(x)
        if self.context_size is not None and context is not None:
            hidden = hidden + self.fc_context(context)
        hidden = self.elu(hidden)
        hidden = self.fc2(hidden)
        hidden = self.glu(hidden)
        
        return self.layer_norm(hidden + residual)


class VariableSelectionNetwork(nn.Module):
    """变量选择网络"""
    def __init__(self, input_size, num_inputs, hidden_size, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_inputs = num_inputs
        
        self.grns = nn.ModuleList([
            GatedResidualNetwork(input_size, hidden_size, hidden_size, dropout)
            for _ in range(num_inputs)
        ])
        
        self.grn_flat = GatedResidualNetwork(
            input_size * num_inputs, hidden_size, num_inputs, dropout
        )
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, inputs):
        # inputs: list of (batch, input_size) or (batch, seq_len, input_size)
        if len(inputs[0].shape) == 2:
            # Static inputs
            flat = torch.cat(inputs, dim=-1)
            weights = self.softmax(self.grn_flat(flat))
            
            processed = torch.stack([grn(inp) for grn, inp in zip(self.grns, inputs)], dim=-1)
            combined = (processed * weights.unsqueeze(1)).sum(dim=-1)
        else:
            # Temporal inputs
            batch_size, seq_len, _ = inputs[0].shape
            flat = torch.cat(inputs, dim=-1)  # (batch, seq_len, input_size * num_inputs)
            
            weights = self.softmax(self.grn_flat(flat.view(-1, flat.size(-1)))).view(batch_size, seq_len, -1)
            
            processed = torch.stack([grn(inp.view(-1, inp.size(-1))).view(batch_size, seq_len, -1) 
                                    for grn, inp in zip(self.grns, inputs)], dim=-1)
            combined = (processed * weights.unsqueeze(2)).sum(dim=-1)
        
        return combined


class InterpretableMultiHeadAttention(nn.Module):
    """可解释多头注意力"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.W_o(context), attn


class TFTPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, n_heads=4, dropout=0.1):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        # 输入嵌入
        self.input_embedding = nn.Linear(input_size, hidden_size)
        self.time_embedding = nn.Linear(1, hidden_size)
        
        # LSTM编码器
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True, dropout=dropout)
        
        # 门控残差网络
        self.grn = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        
        # 自注意力
        self.attention = InterpretableMultiHeadAttention(hidden_size, n_heads, dropout)
        self.attn_layer_norm = nn.LayerNorm(hidden_size)
        
        # 预测头
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + hidden_size, 32),  # context + query_time
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    
    def forward(self, hist_time, hist_value, query_time):
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        
        # 输入嵌入
        x = torch.stack([hist_time, hist_value], dim=-1)  # (batch, seq_len, 2)
        x = self.input_embedding(x)  # (batch, seq_len, hidden)
        
        # LSTM编码
        lstm_out, (h_n, _) = self.lstm(x)
        
        # 门控残差
        grn_out = self.grn(lstm_out.reshape(-1, self.hidden_size)).reshape(batch_size, seq_len, -1)
        
        # 自注意力
        attn_out, _ = self.attention(grn_out, grn_out, grn_out)
        attn_out = self.attn_layer_norm(attn_out + grn_out)
        
        # 取最后时刻
        context = attn_out[:, -1, :]  # (batch, hidden)
        
        # query_time嵌入
        query_emb = self.time_embedding(query_time)  # (batch, hidden)
        
        # 预测
        combined = torch.cat([context, query_emb], dim=-1)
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
    parser = argparse.ArgumentParser(description='TFT eGFR预测模型')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    project_dir, data_dir, results_dir = get_project_paths()
    
    print('=' * 60)
    print('TFT (Temporal Fusion Transformer) 模型')
    print(f'数据目录: {data_dir}')
    print('=' * 60)
    
    train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df)} 条记录, {train_df["ID"].nunique()} 位患者')
    print(f'验证集: {len(val_df)} 条记录, {val_df["ID"].nunique()} 位患者')
    print(f'测试集: {len(test_df)} 条记录, {test_df["ID"].nunique()} 位患者')
    
    print('\n构建样本 (输入5 → 预测1)')
    train_samples = build_samples_basic(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_basic(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_basic(test_df, input_len=5, pred_len=1)
    
    print(f'训练样本: {len(train_samples)}')
    print(f'验证样本: {len(val_samples)}')
    print(f'测试样本: {len(test_samples)}')
    
    train_loader = DataLoader(eGFRDatasetBasic(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDatasetBasic(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDatasetBasic(test_samples), batch_size=args.batch_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用设备: {device}')
    
    model = TFTPredictor(input_size=2, hidden_size=64, n_heads=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {total_params:,}')
    
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    model_save_path = os.path.join(results_dir, 'best_TFT.pth')
    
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
