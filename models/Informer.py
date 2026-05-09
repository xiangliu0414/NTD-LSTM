"""
Informer 模型 - 高效长序列时间序列预测
参考论文: Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting (Zhou et al., 2021)

模型特点:
    - ProbSparse自注意力机制
    - 自注意力蒸馏
    - 生成式解码器

运行示例:
    python Informer.py --epochs 100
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
# 3. Informer 模型定义
# ============================================================

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return self.pe[:, :x.size(1), :]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode='fan_in', nonlinearity='leaky_relu')
    
    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x):
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class ProbAttention(nn.Module):
    """ProbSparse自注意力"""
    def __init__(self, d_model, n_heads, factor=5, dropout=0.1):
        super().__init__()
        self.factor = factor
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def _prob_QK(self, Q, K, sample_k, n_top):
        B, H, L_Q, D = Q.shape
        _, _, L_K, _ = K.shape
        
        # 采样K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, D)
        index_sample = torch.randint(L_K, (L_Q, sample_k))
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)
        
        # 找到稀疏度最高的Q
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]
        
        # 计算稀疏Q
        Q_reduce = Q[torch.arange(B)[:, None, None],
                     torch.arange(H)[None, :, None],
                     M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        
        return Q_K, M_top
    
    def forward(self, queries, keys, values):
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        H = self.n_heads
        
        queries = self.W_Q(queries).view(B, L_Q, H, self.d_k).transpose(1, 2)
        keys = self.W_K(keys).view(B, L_K, H, self.d_k).transpose(1, 2)
        values = self.W_V(values).view(B, L_K, H, self.d_k).transpose(1, 2)
        
        U_part = min(self.factor * int(np.ceil(np.log(L_K))), L_K)
        u = min(self.factor * int(np.ceil(np.log(L_Q))), L_Q)
        
        # 简化版：对于短序列直接使用全注意力
        if L_Q <= 8:
            scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = self.dropout(F.softmax(scores, dim=-1))
            context = torch.matmul(attn, values)
        else:
            scores_top, index = self._prob_QK(queries, keys, U_part, u)
            scale = 1. / math.sqrt(self.d_k)
            scores_top = scores_top * scale
            attn = self.dropout(F.softmax(scores_top, dim=-1))
            
            context = torch.zeros(B, H, L_Q, self.d_k, device=queries.device)
            context[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   index, :] = torch.matmul(attn, values)
        
        context = context.transpose(1, 2).contiguous().view(B, L_Q, -1)
        return self.W_O(context)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=256, dropout=0.1):
        super().__init__()
        self.attention = ProbAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class InformerPredictor(nn.Module):
    def __init__(self, input_size=2, d_model=64, n_heads=4, e_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.enc_embedding = DataEmbedding(input_size, d_model, dropout)
        
        # 编码器
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        
        # 蒸馏层（简化版）
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
            for _ in range(e_layers - 1)
        ])
        
        # 时间嵌入
        self.time_embed = nn.Linear(1, d_model)
        
        # 预测头
        self.fc = nn.Sequential(
            nn.Linear(d_model + d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, hist_time, hist_value, query_time):
        batch_size = hist_time.size(0)
        
        # 输入嵌入
        x = torch.stack([hist_time, hist_value], dim=-1)  # (batch, seq_len, 2)
        enc_out = self.enc_embedding(x)
        
        # 编码器 + 蒸馏
        for i, layer in enumerate(self.encoder_layers):
            enc_out = layer(enc_out)
            if i < len(self.conv_layers):
                enc_out = self.conv_layers[i](enc_out.transpose(1, 2)).transpose(1, 2)
                enc_out = F.gelu(enc_out)
        
        # 取最后时刻
        context = enc_out[:, -1, :]  # (batch, d_model)
        
        # query_time嵌入
        query_emb = self.time_embed(query_time)  # (batch, d_model)
        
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
    parser = argparse.ArgumentParser(description='Informer eGFR预测模型')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    project_dir, data_dir, results_dir = get_project_paths()
    
    print('=' * 60)
    print('Informer 模型')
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
    
    model = InformerPredictor(input_size=2, d_model=64, n_heads=4, e_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {total_params:,}')
    
    print('\n' + '=' * 60)
    print('开始训练')
    print('=' * 60)
    
    best_val_loss = float('inf')
    patience_counter = 0
    model_save_path = os.path.join(results_dir, 'best_Informer.pth')
    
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
