"""
临床导向实验: 三大方向
  方案一A: 非对称Loss (高估加倍惩罚)
  方案一B: 趋势一致性Loss
  方案二:  Late Fusion (NTD-LSTM + 静态特征 + MLP)
  方案三:  MC Dropout 不确定性量化

用法:
  python mymodel/clinical_experiments.py --experiments all
  python mymodel/clinical_experiments.py --experiments asymmetric trend
  python mymodel/clinical_experiments.py --experiments latefusion
  python mymodel/clinical_experiments.py --experiments mcdropout
"""

import os
import sys
import argparse
import random
import time
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, '..', 'models'))
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# NTD-LSTM Cell & Predictor (复用)
# ============================================================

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
            nn.Dropout(dropout),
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
        if query_time.dim() == 3:
            query_time = query_time.squeeze(-1)
        combined = torch.cat([h, query_time], dim=-1)
        return self.fc(combined)

    def extract_hidden(self, hist_time, hist_intervals, hist_value):
        """提取最后隐藏状态 (用于Late Fusion)"""
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        h, c = None, None
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            h, c = self.cell(x_t, h, c, delta_t)
        return h


# ============================================================
# 方案一A: 非对称Loss
# ============================================================

class AsymmetricMSELoss(nn.Module):
    """非对称MSE: 高估肾功能时加倍惩罚
    
    当 pred > target (高估eGFR), 惩罚乘以 (1+alpha)
    当 pred <= target (低估eGFR), 正常惩罚
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        error = pred - target
        sq_error = error ** 2
        # 高估时加倍
        weight = torch.where(error > 0, 1.0 + self.alpha, 1.0)
        return (weight * sq_error).mean()


# ============================================================
# 方案一B: 趋势一致性Loss
# ============================================================

class TrendAwareLoss(nn.Module):
    """趋势一致性Loss: MSE + beta * 趋势MSE
    
    趋势 = pred - last_eGFR vs target - last_eGFR
    确保预测的升降方向与真实一致
    """
    def __init__(self, beta=0.5):
        super().__init__()
        self.beta = beta

    def forward(self, pred, target, last_value):
        # 绝对值MSE
        mse = ((pred - target) ** 2).mean()
        # 趋势MSE: (pred - last) vs (target - last)
        pred_trend = pred - last_value
        target_trend = target - last_value
        trend_mse = ((pred_trend - target_trend) ** 2).mean()
        return mse + self.beta * trend_mse


# ============================================================
# 方案二: Late Fusion Model
# ============================================================

class LateFusionPredictor(nn.Module):
    """Late Fusion: NTD-LSTM动态特征 + 静态特征 → MLP
    
    动态分支: NTD-LSTM提取hidden state (hidden_size维)
    静态分支: [gender, age, 移植类型编码] → Embedding
    融合: concat → MLP → 预测
    """
    def __init__(self, input_size=2, hidden_size=48, n_static=3, output_size=1, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = NTDLSTMCell(input_size, hidden_size)
        
        # 静态特征处理
        self.static_fc = nn.Sequential(
            nn.Linear(n_static, 16),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 融合层: hidden + static_embed + query_time
        fusion_size = hidden_size + 16 + 1
        self.fc = nn.Sequential(
            nn.Linear(fusion_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_size)
        )

    def forward(self, hist_time, hist_intervals, hist_value, query_time, static_features=None):
        batch_size = hist_time.size(0)
        seq_len = hist_time.size(1)
        h, c = None, None
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            h, c = self.cell(x_t, h, c, delta_t)

        if query_time.dim() == 3:
            query_time = query_time.squeeze(-1)

        if static_features is not None:
            static_embed = self.static_fc(static_features)
            combined = torch.cat([h, static_embed, query_time], dim=-1)
        else:
            # fallback: 用零填充静态部分
            static_embed = torch.zeros(batch_size, 16, device=h.device)
            combined = torch.cat([h, static_embed, query_time], dim=-1)
        return self.fc(combined)


# ============================================================
# 数据集
# ============================================================

class eGFRDataset(Dataset):
    """标准数据集"""
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        item = {
            'hist_time': torch.tensor(s['hist_time'], dtype=torch.float32),
            'hist_intervals': torch.tensor(s['hist_intervals'], dtype=torch.float32),
            'hist_value': torch.tensor(s['hist_value'], dtype=torch.float32),
            'query_time': torch.tensor(s['query_time'], dtype=torch.float32),
            'target_value': torch.tensor(s['target_value'], dtype=torch.float32),
            'last_value': torch.tensor([s['hist_value'][-1]], dtype=torch.float32),
        }
        if 'static_features' in s:
            item['static_features'] = torch.tensor(s['static_features'], dtype=torch.float32)
        return item


def build_samples_with_static(df, input_len=5, pred_len=1):
    """构建带静态特征的样本"""
    samples = []
    window_size = input_len + pred_len

    # 检查是否有静态特征列
    has_gender = 'gender' in df.columns
    has_age = 'age' in df.columns
    
    # 移植类型编码
    transplant_col = None
    for col in df.columns:
        if '移植' in str(col) or 'transplant' in str(col).lower():
            transplant_col = col
            break
    
    if transplant_col:
        transplant_types = df[transplant_col].unique()
        transplant_map = {t: i for i, t in enumerate(transplant_types)}
        n_types = len(transplant_types)
    
    for patient_id, group in df.groupby('ID'):
        group = group.reset_index(drop=True)
        n_records = len(group)
        if n_records < window_size:
            continue

        # 提取静态特征 (每个患者一组)
        static = []
        if has_gender:
            static.append(float(group['gender'].iloc[0]))
        else:
            static.append(0.0)
        if has_age:
            age_val = float(group['age'].iloc[0])
            static.append(age_val / 80.0)  # 归一化
        else:
            static.append(0.0)
        if transplant_col:
            t_type = group[transplant_col].iloc[0]
            static.append(float(transplant_map.get(t_type, 0)) / max(n_types - 1, 1))
        else:
            static.append(0.0)

        for i in range(n_records - window_size + 1):
            window = group.iloc[i:i + window_size]
            times = window['结果出来时间'].values
            base_time = times[0]
            time_deltas = [(pd.Timestamp(t) - pd.Timestamp(base_time)).days for t in times]
            time_intervals = [0] + [time_deltas[j] - time_deltas[j - 1] for j in range(1, len(time_deltas))]

            hist_time = np.array(time_deltas[:input_len], dtype=np.float32)
            hist_intervals = np.array(time_intervals[:input_len], dtype=np.float32)
            hist_value = window['eGFR'].values[:input_len].astype(np.float32)
            query_time = np.array(time_deltas[input_len:input_len + pred_len], dtype=np.float32)
            target_value = window['eGFR'].values[input_len:input_len + pred_len].astype(np.float32)

            samples.append({
                'hist_time': hist_time,
                'hist_intervals': hist_intervals,
                'hist_value': hist_value,
                'query_time': query_time,
                'target_value': target_value,
                'static_features': np.array(static, dtype=np.float32),
            })

    return samples


# ============================================================
# 训练与评估
# ============================================================

def train_epoch_standard(model, loader, optimizer, criterion, device, use_static=False):
    model.train()
    total_loss = 0
    for batch in loader:
        ht = batch['hist_time'].to(device)
        hi = batch['hist_intervals'].to(device)
        hv = batch['hist_value'].to(device)
        qt = batch['query_time'].to(device)
        tgt = batch['target_value'].to(device)

        optimizer.zero_grad()
        if use_static and 'static_features' in batch:
            sf = batch['static_features'].to(device)
            pred = model(ht, hi, hv, qt, sf)
        else:
            pred = model(ht, hi, hv, qt)
        loss = criterion(pred, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(tgt)
    return total_loss / len(loader.dataset)


def train_epoch_trend(model, loader, optimizer, criterion, device):
    """带趋势loss的训练"""
    model.train()
    total_loss = 0
    for batch in loader:
        ht = batch['hist_time'].to(device)
        hi = batch['hist_intervals'].to(device)
        hv = batch['hist_value'].to(device)
        qt = batch['query_time'].to(device)
        tgt = batch['target_value'].to(device)
        lv = batch['last_value'].to(device)

        optimizer.zero_grad()
        pred = model(ht, hi, hv, qt)
        loss = criterion(pred, tgt, lv)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(tgt)
    return total_loss / len(loader.dataset)


def evaluate_model(model, loader, device, use_static=False):
    """标准评估"""
    model.eval()
    all_preds, all_targets, all_last = [], [], []
    with torch.no_grad():
        for batch in loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)

            if use_static and 'static_features' in batch:
                sf = batch['static_features'].to(device)
                pred = model(ht, hi, hv, qt, sf)
            else:
                pred = model(ht, hi, hv, qt)

            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(tgt.cpu().numpy().flatten())
            all_last.extend(batch['last_value'].numpy().flatten())

    preds = np.array(all_preds)
    targets = np.array(all_targets)
    lasts = np.array(all_last)

    rmse = np.sqrt(mean_squared_error(targets, preds))
    mae = mean_absolute_error(targets, preds)
    r2 = r2_score(targets, preds)

    # 多阈值临床分析
    # KDIGO/FDA认可的eGFR下降替代终点: 30%, 40%
    # 额外: 25% (KDIGO "certain decline"), 50% (接近肌酐翻倍)
    # CKD分期: eGFR<30 (G4), eGFR<15 (G5)
    thresholds = [0.25, 0.30, 0.40, 0.50]
    decline_analysis = {}
    for thr in thresholds:
        mask = targets < (lasts * (1 - thr))
        n_det = int(mask.sum())
        if n_det > 0:
            overest = float((preds[mask] > targets[mask]).sum()) / float(n_det)
            d_rmse = float(np.sqrt(mean_squared_error(targets[mask], preds[mask])))
        else:
            overest = 0.0
            d_rmse = 0.0
        decline_analysis[f'decline_{int(thr*100)}pct'] = {
            'n': n_det, 'overestimate_rate': overest, 'rmse': d_rmse
        }

    # CKD G4/G5 绝对阈值
    for stage_name, stage_thr in [('CKD_G4', 30), ('CKD_G5', 15)]:
        mask = targets < stage_thr
        n_det = int(mask.sum())
        if n_det > 0:
            overest = float((preds[mask] > targets[mask]).sum()) / float(n_det)
            d_rmse = float(np.sqrt(mean_squared_error(targets[mask], preds[mask])))
        else:
            overest = 0.0
            d_rmse = 0.0
        decline_analysis[stage_name] = {
            'n': n_det, 'overestimate_rate': overest, 'rmse': d_rmse
        }

    # 向后兼容: 使用30%作为主要报告指标 (KDIGO认可)
    main_decline = decline_analysis.get('decline_30pct', {'n': 0, 'overestimate_rate': 0, 'rmse': 0})

    return {
        'rmse': rmse, 'mae': mae, 'r2': r2,
        'n_deterioration': main_decline['n'],
        'overestimate_rate': main_decline['overestimate_rate'],
        'det_rmse': main_decline['rmse'],
        'decline_analysis': decline_analysis,
    }


def mc_dropout_predict(model, loader, device, n_forward=50):
    """MC Dropout: 多次前向传播, 保持Dropout开启"""
    model.train()  # 关键: 保持train模式 → Dropout不关闭
    
    all_means, all_stds = [], []
    all_targets, all_lasts = [], []
    
    with torch.no_grad():
        for batch in loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)
            
            # 多次前向传播
            preds_list = []
            for _ in range(n_forward):
                pred = model(ht, hi, hv, qt)
                preds_list.append(pred.cpu().numpy())
            
            preds_array = np.stack(preds_list, axis=0)  # (n_forward, batch, 1)
            mean_pred = preds_array.mean(axis=0).flatten()
            std_pred = preds_array.std(axis=0).flatten()
            
            all_means.extend(mean_pred)
            all_stds.extend(std_pred)
            all_targets.extend(tgt.cpu().numpy().flatten())
            all_lasts.extend(batch['last_value'].numpy().flatten())
    
    means = np.array(all_means)
    stds = np.array(all_stds)
    targets = np.array(all_targets)
    lasts = np.array(all_lasts)
    
    # 基本指标
    rmse = np.sqrt(mean_squared_error(targets, means))
    mae = mean_absolute_error(targets, means)
    r2 = r2_score(targets, means)
    
    # 95% 置信区间覆盖率
    lower = means - 1.96 * stds
    upper = means + 1.96 * stds
    coverage = ((targets >= lower) & (targets <= upper)).mean()
    
    # 不确定性-误差相关性
    errors = np.abs(targets - means)
    correlation = np.corrcoef(stds, errors)[0, 1]
    
    # 按不确定性分组分析
    q25, q50, q75 = np.percentile(stds, [25, 50, 75])
    low_unc_mask = stds <= q25
    high_unc_mask = stds >= q75
    
    low_unc_rmse = np.sqrt(mean_squared_error(targets[low_unc_mask], means[low_unc_mask])) if low_unc_mask.sum() > 0 else 0
    high_unc_rmse = np.sqrt(mean_squared_error(targets[high_unc_mask], means[high_unc_mask])) if high_unc_mask.sum() > 0 else 0
    
    return {
        'rmse': rmse, 'mae': mae, 'r2': r2,
        'mean_std': float(stds.mean()),
        'coverage_95': float(coverage),
        'uncertainty_error_corr': float(correlation),
        'low_uncertainty_rmse': low_unc_rmse,
        'high_uncertainty_rmse': high_unc_rmse,
        'stds': stds,
        'means': means,
        'targets': targets,
        'errors': errors,
    }


# ============================================================
# 实验运行器
# ============================================================

def run_experiment(name, model, train_loader, val_loader, test_loader,
                   criterion, device, args, use_trend_loss=False, use_static=False):
    """通用实验运行"""
    print(f'\n{"=" * 60}')
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  {name}  (参数: {param_count:,})')
    print('=' * 60)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_rmse = float('inf')
    patience_counter = 0
    best_state = None
    best_epoch = 0
    t0 = time.time()
    
    for epoch in range(1, args.epochs + 1):
        if use_trend_loss:
            train_loss = train_epoch_trend(model, train_loader, optimizer, criterion, device)
        else:
            train_loss = train_epoch_standard(model, train_loader, optimizer, criterion, device, use_static=use_static)
        
        # 验证
        val_metrics = evaluate_model(model, val_loader, device, use_static=use_static)
        val_rmse = val_metrics['rmse']
        scheduler.step(val_rmse)
        
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            if epoch <= 30 or epoch % 5 == 0:
                print(f'  Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val RMSE: {val_rmse:.4f} R²: {val_metrics["r2"]:.4f} ★')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'  早停 @ Epoch {epoch} (patience={args.patience})')
                break
    
    elapsed = time.time() - t0
    
    if best_state:
        model.load_state_dict(best_state)
    
    # 测试评估
    test_metrics = evaluate_model(model, test_loader, device, use_static=use_static)
    print(f'\n  测试结果: RMSE={test_metrics["rmse"]:.4f}  MAE={test_metrics["mae"]:.4f}  R²={test_metrics["r2"]:.4f}')
    print(f'  参数量: {param_count:,}  训练时间: {elapsed:.1f}s  最佳Epoch: {best_epoch}')
    
    # 多阈值临床分析
    da = test_metrics.get('decline_analysis', {})
    if da:
        print(f'\n  临床分层分析 (eGFR下降阈值 / CKD分期):')
        print(f'  {"阈值":<16s} {"样本数":>6s} {"高估率":>8s} {"RMSE":>8s}')
        print(f'  {"-"*40}')
        for key in ['decline_25pct', 'decline_30pct', 'decline_40pct', 'decline_50pct', 'CKD_G4', 'CKD_G5']:
            if key in da:
                d = da[key]
                label = key.replace('decline_', '↓').replace('pct', '%').replace('_', ' ')
                print(f'  {label:<16s} {d["n"]:>6d} {d["overestimate_rate"]:>7.1%} {d["rmse"]:>8.4f}')
    
    print(f'  主要指标(↓30%): {test_metrics["n_deterioration"]}个恶化, 高估率={test_metrics["overestimate_rate"]:.1%}, RMSE={test_metrics["det_rmse"]:.4f}')
    
    test_metrics['name'] = name
    test_metrics['params'] = param_count
    test_metrics['time'] = elapsed
    test_metrics['best_epoch'] = best_epoch
    return model, test_metrics


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='临床导向实验')
    parser.add_argument('--hidden_size', type=int, default=48)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dataset', type=str, default='sh', choices=['sh', 'mimic', 'mimic_kt'])
    parser.add_argument('--alpha', type=float, default=1.0, help='非对称Loss惩罚系数')
    parser.add_argument('--beta', type=float, default=0.5, help='趋势Loss权重')
    parser.add_argument('--mc_samples', type=int, default=50, help='MC Dropout采样次数')
    parser.add_argument('--dropout', type=float, default=0.15, help='Dropout率 (MC Dropout用)')
    parser.add_argument('--experiments', nargs='+',
                        default=['all'],
                        help='要运行的实验: baseline, asymmetric, trend, latefusion, mcdropout, combo, all')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    exps = args.experiments
    if 'all' in exps:
        exps = ['baseline', 'asymmetric', 'trend', 'latefusion', 'mcdropout', 'combo']

    print('=' * 60)
    print('临床导向实验')
    print('=' * 60)
    print(f'设备: {device}')
    print(f'实验: {exps}')
    print(f'超参数: hidden={args.hidden_size}, lr={args.lr}, batch={args.batch_size}')
    if 'asymmetric' in exps or 'combo' in exps:
        print(f'非对称Loss alpha={args.alpha}')
    if 'trend' in exps:
        print(f'趋势Loss beta={args.beta}')
    if 'mcdropout' in exps or 'combo' in exps:
        print(f'MC Dropout: samples={args.mc_samples}, dropout={args.dropout}')

    # 加载数据
    _, data_dir, results_dir = get_project_paths(dataset=args.dataset)
    print(f'\n加载数据: {data_dir}')
    train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df):,} 条, 验证集: {len(val_df):,} 条, 测试集: {len(test_df):,} 条')

    # 构建样本
    need_static = 'latefusion' in exps
    if need_static:
        train_samples = build_samples_with_static(train_df)
        val_samples = build_samples_with_static(val_df)
        test_samples = build_samples_with_static(test_df)
    else:
        # 标准样本 + last_value
        train_samples_raw = build_samples_with_intervals(train_df)
        val_samples_raw = build_samples_with_intervals(val_df)
        test_samples_raw = build_samples_with_intervals(test_df)
        train_samples = train_samples_raw
        val_samples = val_samples_raw
        test_samples = test_samples_raw

    print(f'样本: 训练={len(train_samples):,}, 验证={len(val_samples):,}, 测试={len(test_samples):,}')

    train_dataset = eGFRDataset(train_samples)
    val_dataset = eGFRDataset(val_samples)
    test_dataset = eGFRDataset(test_samples)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    all_results = []

    # --- Baseline: 标准MSE ---
    if 'baseline' in exps:
        set_seed(args.seed)
        model = NTDLSTMPredictor(hidden_size=args.hidden_size).to(device)
        criterion = nn.MSELoss()
        model, metrics = run_experiment(
            'NTD-LSTM (MSE基线)', model, train_loader, val_loader, test_loader,
            criterion, device, args)
        all_results.append(metrics)

    # --- 方案一A: 非对称Loss ---
    if 'asymmetric' in exps:
        set_seed(args.seed)
        model = NTDLSTMPredictor(hidden_size=args.hidden_size).to(device)
        criterion = AsymmetricMSELoss(alpha=args.alpha)
        model, metrics = run_experiment(
            f'非对称Loss (α={args.alpha})', model, train_loader, val_loader, test_loader,
            criterion, device, args)
        all_results.append(metrics)

    # --- 方案一B: 趋势一致性Loss ---
    if 'trend' in exps:
        set_seed(args.seed)
        model = NTDLSTMPredictor(hidden_size=args.hidden_size).to(device)
        criterion = TrendAwareLoss(beta=args.beta)
        model, metrics = run_experiment(
            f'趋势一致性Loss (β={args.beta})', model, train_loader, val_loader, test_loader,
            criterion, device, args, use_trend_loss=True)
        all_results.append(metrics)

    # --- 方案二: Late Fusion ---
    if 'latefusion' in exps:
        set_seed(args.seed)
        model = LateFusionPredictor(hidden_size=args.hidden_size, n_static=3).to(device)
        criterion = nn.MSELoss()
        model, metrics = run_experiment(
            'Late Fusion (NTD-LSTM+静态)', model, train_loader, val_loader, test_loader,
            criterion, device, args, use_static=True)
        all_results.append(metrics)

    # --- 方案三: MC Dropout ---
    if 'mcdropout' in exps:
        set_seed(args.seed)
        # 使用稍高dropout训练
        model = NTDLSTMPredictor(hidden_size=args.hidden_size, dropout=args.dropout).to(device)
        criterion = nn.MSELoss()
        model, metrics = run_experiment(
            f'MC Dropout训练 (p={args.dropout})', model, train_loader, val_loader, test_loader,
            criterion, device, args)
        all_results.append(metrics)
        
        # MC Dropout推理
        print(f'\n{"=" * 60}')
        print(f'  MC Dropout 不确定性量化 (N={args.mc_samples})')
        print('=' * 60)
        
        mc_results = mc_dropout_predict(model, test_loader, device, n_forward=args.mc_samples)
        print(f'  MC预测: RMSE={mc_results["rmse"]:.4f}  MAE={mc_results["mae"]:.4f}  R²={mc_results["r2"]:.4f}')
        print(f'  平均不确定性 (σ): {mc_results["mean_std"]:.4f}')
        print(f'  95%置信区间覆盖率: {mc_results["coverage_95"]:.2%}')
        print(f'  不确定性-误差相关性: {mc_results["uncertainty_error_corr"]:.4f}')
        print(f'  低不确定性样本RMSE: {mc_results["low_uncertainty_rmse"]:.4f}')
        print(f'  高不确定性样本RMSE: {mc_results["high_uncertainty_rmse"]:.4f}')
        
        # 保存MC结果
        mc_save = {
            'rmse': float(mc_results['rmse']),
            'mae': float(mc_results['mae']),
            'r2': float(mc_results['r2']),
            'mean_std': float(mc_results['mean_std']),
            'coverage_95': float(mc_results['coverage_95']),
            'uncertainty_error_corr': float(mc_results['uncertainty_error_corr']),
            'low_uncertainty_rmse': float(mc_results['low_uncertainty_rmse']),
            'high_uncertainty_rmse': float(mc_results['high_uncertainty_rmse']),
        }
        all_results.append({
            'name': f'MC Dropout推理 (N={args.mc_samples})',
            'rmse': mc_results['rmse'], 'mae': mc_results['mae'], 'r2': mc_results['r2'],
            'n_deterioration': 0, 'overestimate_rate': 0, 'det_rmse': 0,
            'params': metrics['params'], 'time': 0, 'best_epoch': 0,
            'mc_details': mc_save,
        })

    # --- 组合: MC Dropout + 非对称Loss ---
    if 'combo' in exps:
        set_seed(args.seed)
        model = NTDLSTMPredictor(hidden_size=args.hidden_size, dropout=args.dropout).to(device)
        criterion = AsymmetricMSELoss(alpha=args.alpha)
        model, metrics = run_experiment(
            f'MC Dropout+非对称Loss (p={args.dropout},α={args.alpha})', model, train_loader, val_loader, test_loader,
            criterion, device, args)
        all_results.append(metrics)
        
        # MC Dropout推理
        print(f'\n{"=" * 60}')
        print(f'  组合方案 MC Dropout 不确定性量化 (N={args.mc_samples})')
        print('=' * 60)
        
        mc_results = mc_dropout_predict(model, test_loader, device, n_forward=args.mc_samples)
        print(f'  MC预测: RMSE={mc_results["rmse"]:.4f}  MAE={mc_results["mae"]:.4f}  R²={mc_results["r2"]:.4f}')
        print(f'  平均不确定性 (σ): {mc_results["mean_std"]:.4f}')
        print(f'  95%置信区间覆盖率: {mc_results["coverage_95"]:.2%}')
        print(f'  不确定性-误差相关性: {mc_results["uncertainty_error_corr"]:.4f}')
        print(f'  低不确定性样本RMSE: {mc_results["low_uncertainty_rmse"]:.4f}')
        print(f'  高不确定性样本RMSE: {mc_results["high_uncertainty_rmse"]:.4f}')
        
        all_results.append({
            'name': f'组合MC推理 (N={args.mc_samples})',
            'rmse': mc_results['rmse'], 'mae': mc_results['mae'], 'r2': mc_results['r2'],
            'n_deterioration': 0, 'overestimate_rate': 0, 'det_rmse': 0,
            'params': metrics['params'], 'time': 0, 'best_epoch': 0,
        })

    # ============================================================
    # 汇总
    # ============================================================
    if all_results:
        print(f'\n{"=" * 60}')
        print('汇总对比')
        print('=' * 60)
        
        # 找baseline R²
        baseline_r2 = None
        for r in all_results:
            if '基线' in r['name']:
                baseline_r2 = r['r2']
                break
        if baseline_r2 is None:
            baseline_r2 = 0.9294  # 默认
        
        print(f'{"方案":<30s} {"RMSE":>8s} {"MAE":>8s} {"R²":>8s} {"vs基线":>10s} {"高估率":>8s} {"恶化RMSE":>10s}')
        print('-' * 84)
        for r in sorted(all_results, key=lambda x: -x['r2']):
            diff = f'{(r["r2"] - baseline_r2) * 100:+.2f}%' if r['r2'] != baseline_r2 else '—'
            overest = f'{r["overestimate_rate"]:.1%}' if r['n_deterioration'] > 0 else '-'
            det_rmse = f'{r["det_rmse"]:.4f}' if r['n_deterioration'] > 0 else '-'
            print(f'{r["name"]:<30s} {r["rmse"]:8.4f} {r["mae"]:8.4f} {r["r2"]:8.4f} {diff:>10s} {overest:>8s} {det_rmse:>10s}')
    
    print('\n完成!')


if __name__ == '__main__':
    main()
