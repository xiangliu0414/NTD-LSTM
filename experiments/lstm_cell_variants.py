"""
LSTM Cell 内部结构变体实验

4个方案对比:
1. UnifiedGate-NTD-LSTM: 合并decay+forget门，消除双重遗忘
2. ValueAware-NTD-LSTM: eGFR值变化感知衰减
3. Residual-NTD-LSTM: 残差预测 + 耦合门(f=1-i)
4. Peephole-NTD-LSTM: Peephole连接 + 时间衰减

基线: NTD-LSTM (log1p衰减)
"""

import os
import sys
import argparse
import random
import time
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


# ============================================================
# 基线: NTD-LSTM Cell
# ============================================================

class NTDLSTMCell(nn.Module):
    """基线: 非线性时间衰减LSTM"""
    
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


# ============================================================
# 方案1: UnifiedGate-NTD-LSTM (合并decay+forget门)
# ============================================================

class UnifiedGateCell(nn.Module):
    """合并时间衰减和遗忘门为统一门，消除双重遗忘"""
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        # 统一遗忘门: 同时看[x,h]和时间间隔
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_f_time = nn.Linear(1, hidden_size, bias=False)  # 时间贡献(无bias避免冗余)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        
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
        
        combined = torch.cat([x, h_prev], dim=-1)
        
        # 统一遗忘门: 内容信息 + 时间信息 → 一个门
        log_delta_t = torch.log1p(delta_t)
        f_unified = torch.sigmoid(self.W_f(combined) + self.W_f_time(log_delta_t))
        
        i = torch.sigmoid(self.W_i(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        # 单次遗忘，不再有 decay * f 的双重衰减
        c = f_unified * c_prev + i * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 方案2: ValueAware-NTD-LSTM (值变化感知衰减)
# ============================================================

class ValueAwareCell(nn.Module):
    """值变化感知衰减: 衰减同时考虑时间间隔和eGFR变化幅度"""
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        
        # 衰减: 同时看时间间隔 + 值变化幅度
        self.W_decay = nn.Linear(2, hidden_size)  # [log_delta_t, value_change]
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.constant_(self.W_f.bias, 1.0)
        
    def forward(self, x, h_prev, c_prev, delta_t, prev_value=None, curr_value=None):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # 计算值变化幅度
        if prev_value is not None and curr_value is not None:
            value_change = torch.abs(curr_value - prev_value)  # (batch, 1)
        else:
            value_change = torch.zeros(batch_size, 1, device=device)
        
        # 衰减: [时间间隔, 值变化] → 联合决定衰减速度
        log_delta_t = torch.log1p(delta_t)
        decay_input = torch.cat([log_delta_t, value_change], dim=-1)  # (batch, 2)
        decay = torch.sigmoid(self.W_decay(decay_input))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        c = f * c_decayed + i * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 方案3: Residual-NTD-LSTM (残差预测 + 耦合门)
# ============================================================

class ResidualCoupledCell(nn.Module):
    """残差+耦合门: f=1-i减少参数，预测变化量Δ"""
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        # 耦合门: 只需要i和o (f = 1 - i)
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_i_time = nn.Linear(1, hidden_size, bias=False)  # 时间影响输入门
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x, h_prev, c_prev, delta_t):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        
        combined = torch.cat([x, h_prev], dim=-1)
        log_delta_t = torch.log1p(delta_t)
        
        # 耦合门: i门融合时间信息，f = 1 - i
        i = torch.sigmoid(self.W_i(combined) + self.W_i_time(log_delta_t))
        f = 1.0 - i  # 耦合!
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        c = f * c_prev + i * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 方案4: Peephole-NTD-LSTM (Peephole连接 + 时间衰减)
# ============================================================

class PeepholeCell(nn.Module):
    """Peephole + 时间衰减: 门可以看到cell state"""
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        self.W_decay = nn.Linear(1, hidden_size)
        
        # Peephole: 对角连接 (用element-wise参数)
        self.V_i = nn.Parameter(torch.zeros(hidden_size))
        self.V_f = nn.Parameter(torch.zeros(hidden_size))
        self.V_o = nn.Parameter(torch.zeros(hidden_size))
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.constant_(self.W_f.bias, 1.0)
        # Peephole参数小初始化
        nn.init.uniform_(self.V_i, -0.1, 0.1)
        nn.init.uniform_(self.V_f, -0.1, 0.1)
        nn.init.uniform_(self.V_o, -0.1, 0.1)
        
    def forward(self, x, h_prev, c_prev, delta_t):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # 时间衰减
        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.W_decay(log_delta_t))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        
        # Peephole: 门看到衰减后的cell state
        i = torch.sigmoid(self.W_i(combined) + self.V_i * c_decayed)
        f = torch.sigmoid(self.W_f(combined) + self.V_f * c_decayed)
        c_tilde = torch.tanh(self.W_c(combined))
        
        c = f * c_decayed + i * c_tilde
        
        # 输出门看最终的cell state
        o = torch.sigmoid(self.W_o(combined) + self.V_o * c)
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 方案5: CoupledGates (纯耦合门, i=1-f, 保留NTD时间衰减)
# ============================================================

class CoupledGatesCell(nn.Module):
    """纯耦合门: 取消独立输入门, i=1-f, 减少参数防过拟合
    
    公式: C_t = f_t * C_decayed + (1-f_t) * C̃_t
    """
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        # 只保留f, o, c三个门 (i由f导出)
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
        
        # NTD时间衰减
        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.W_decay(log_delta_t))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        
        # 耦合门: f为主导, i = 1 - f
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        # C_t = f * C_decayed + (1-f) * C̃_t
        c = f * c_decayed + (1.0 - f) * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 方案6: InternalResidual-LSTM (cell内部残差连接)
# ============================================================

class InternalResidualCell(nn.Module):
    """内部残差连接: h_t = o*tanh(C_t) + W_res·x_t
    
    在最后一步计算h时, 强制加入当前输入x_t的线性映射,
    确保模型能直接参考当前时刻的输入特征。
    """
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        self.W_decay = nn.Linear(1, hidden_size)
        
        # 残差映射: 将输入x_t映射到hidden_size维
        self.W_res = nn.Linear(input_size, hidden_size, bias=False)
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.constant_(self.W_f.bias, 1.0)
        # 残差权重小初始化, 避免初始时过度影响
        nn.init.uniform_(self.W_res.weight, -0.05, 0.05)
        
    def forward(self, x, h_prev, c_prev, delta_t):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        
        # NTD时间衰减
        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.W_decay(log_delta_t))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))
        
        c = f * c_decayed + i * c_tilde
        
        # 内部残差: h = o*tanh(C) + W_res·x
        h = o * torch.tanh(c) + self.W_res(x)
        
        return h, c


# ============================================================
# 方案7: TrendAware Cell (显式趋势注入)
# ============================================================

class TrendAwareCell(nn.Module):
    """趋势感知Cell: 将Δx注入候选记忆计算
    
    公式: C̃_t = tanh(W_C · [h_{t-1}, x_t, Δx_t] + b_C)
    其中 Δx_t = eGFR_t - eGFR_{t-1}
    
    赋予LSTM极强的局部趋势感知能力。
    """
    
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        
        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        # 候选记忆: 额外接收Δx (1维)
        self.W_c = nn.Linear(combined_size + 1, hidden_size)
        self.W_decay = nn.Linear(1, hidden_size)
        
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.constant_(self.W_f.bias, 1.0)
        
    def forward(self, x, h_prev, c_prev, delta_t, delta_x=None):
        batch_size = x.size(0)
        device = x.device
        
        if h_prev is None:
            h_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, self.hidden_size, device=device)
        if delta_x is None:
            delta_x = torch.zeros(batch_size, 1, device=device)
        
        # NTD时间衰减
        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.W_decay(log_delta_t))
        c_decayed = c_prev * decay
        
        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        
        # 趋势注入: [h, x, Δx] → 候选记忆
        combined_trend = torch.cat([x, h_prev, delta_x], dim=-1)
        c_tilde = torch.tanh(self.W_c(combined_trend))
        
        c = f * c_decayed + i * c_tilde
        h = o * torch.tanh(c)
        
        return h, c


# ============================================================
# 统一Predictor
# ============================================================

class CellPredictor(nn.Module):
    """通用预测模型 (适用于所有cell变体)"""
    
    def __init__(self, cell, hidden_size, output_size=1, residual=False):
        super().__init__()
        self.cell = cell
        self.hidden_size = hidden_size
        self.residual = residual
        self.is_value_aware = isinstance(cell, ValueAwareCell)
        self.is_trend_aware = isinstance(cell, TrendAwareCell)
        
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
        
        h, c = None, None
        prev_val = None
        
        for t in range(seq_len):
            x_t = torch.stack([hist_time[:, t], hist_value[:, t]], dim=-1)
            delta_t = hist_intervals[:, t:t+1]
            curr_val = hist_value[:, t:t+1]
            
            if self.is_value_aware:
                h, c = self.cell(x_t, h, c, delta_t, prev_value=prev_val, curr_value=curr_val)
            elif self.is_trend_aware:
                # Δx = eGFR_t - eGFR_{t-1}
                if prev_val is not None:
                    delta_x = curr_val - prev_val
                else:
                    delta_x = None
                h, c = self.cell(x_t, h, c, delta_t, delta_x=delta_x)
            else:
                h, c = self.cell(x_t, h, c, delta_t)
            
            prev_val = curr_val
        
        if query_time.dim() == 3:
            query_time = query_time.squeeze(-1)
        combined = torch.cat([h, query_time], dim=-1)
        output = self.fc(combined)
        
        # 残差模式: 预测 Δ + 最后一个eGFR值
        if self.residual:
            last_value = hist_value[:, -1:].detach()
            output = output + last_value
        
        return output


# ============================================================
# 模型工厂
# ============================================================

def create_model(variant, hidden_size=48, input_size=2):
    """创建指定变体的模型"""
    if variant == 'NTD_LSTM':
        cell = NTDLSTMCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'UnifiedGate':
        cell = UnifiedGateCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'ValueAware':
        cell = ValueAwareCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'ResidualCoupled':
        cell = ResidualCoupledCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size, residual=True)
    elif variant == 'Peephole':
        cell = PeepholeCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'CoupledGates':
        cell = CoupledGatesCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'InternalResidual':
        cell = InternalResidualCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    elif variant == 'TrendAware':
        cell = TrendAwareCell(input_size, hidden_size)
        return CellPredictor(cell, hidden_size)
    else:
        raise ValueError(f'未知变体: {variant}')


# ============================================================
# 数据集
# ============================================================

class eGFRDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'hist_time': torch.tensor(s['hist_time'], dtype=torch.float32),
            'hist_intervals': torch.tensor(s['hist_intervals'], dtype=torch.float32),
            'hist_value': torch.tensor(s['hist_value'], dtype=torch.float32),
            'query_time': torch.tensor(s['query_time'], dtype=torch.float32),
            'target_value': torch.tensor(s['target_value'], dtype=torch.float32),
        }


# ============================================================
# 训练与评估
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in loader:
        ht = batch['hist_time'].to(device)
        hi = batch['hist_intervals'].to(device)
        hv = batch['hist_value'].to(device)
        qt = batch['query_time'].to(device)
        target = batch['target_value'].to(device)
        
        optimizer.zero_grad()
        pred = model(ht, hi, hv, qt)
        loss = criterion(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(target)
    
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            target = batch['target_value'].to(device)
            
            pred = model(ht, hi, hv, qt)
            preds.append(pred.cpu().numpy())
            targets.append(target.cpu().numpy())
    
    preds = np.concatenate(preds).flatten()
    targets = np.concatenate(targets).flatten()
    
    rmse = np.sqrt(mean_squared_error(targets, preds))
    mae = mean_absolute_error(targets, preds)
    r2 = r2_score(targets, preds)
    
    return rmse, mae, r2


def run_experiment(variant, train_loader, val_loader, test_loader,
                   hidden_size, lr, epochs, patience, device):
    """运行单个变体的实验"""
    model = create_model(variant, hidden_size=hidden_size)
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n{"="*60}')
    print(f'  {variant}  (参数: {n_params:,})')
    print(f'{"="*60}')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_loss = float('inf')
    wait = 0
    best_state = None
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_rmse, val_mae, val_r2 = evaluate(model, val_loader, device)
        val_loss = val_rmse
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
            marker = ' ★'
        else:
            wait += 1
            marker = ''
        
        if epoch % 10 == 0 or epoch == 1 or marker:
            print(f'  Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | '
                  f'Val RMSE: {val_rmse:.4f} R²: {val_r2:.4f}{marker}')
        
        if wait >= patience:
            print(f'  早停 @ Epoch {epoch} (patience={patience})')
            break
    
    train_time = time.time() - start_time
    
    # 加载最佳模型测试
    model.load_state_dict(best_state)
    model = model.to(device)
    test_rmse, test_mae, test_r2 = evaluate(model, test_loader, device)
    
    print(f'\n  测试结果: RMSE={test_rmse:.4f}  MAE={test_mae:.4f}  R²={test_r2:.4f}')
    print(f'  参数量: {n_params:,}  训练时间: {train_time:.1f}s')
    
    return {
        'variant': variant,
        'rmse': test_rmse,
        'mae': test_mae,
        'r2': test_r2,
        'params': n_params,
        'train_time': train_time,
        'best_epoch': epoch - wait,
    }


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='LSTM Cell 变体对比实验')
    parser.add_argument('--hidden_size', type=int, default=48)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dataset', type=str, default='sh',
                        choices=['sh', 'mimic', 'mimic_kt'],
                        help='数据集: sh(私有), mimic(MIMIC全体), mimic_kt(MIMIC肾移植)')
    parser.add_argument('--max_patients', type=int, default=0,
                        help='MIMIC最大患者数 (0=全部)')
    parser.add_argument('--variants', nargs='+',  
                        default=['NTD_LSTM', 'CoupledGates', 'InternalResidual', 'TrendAware'],
                        help='要测试的变体')
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print('=' * 60)
    print('LSTM Cell 内部结构变体对比实验')
    print('=' * 60)
    print(f'设备: {device}')
    print(f'数据集: {args.dataset}')
    print(f'超参数: hidden={args.hidden_size}, lr={args.lr}, batch={args.batch_size}')
    print(f'变体: {args.variants}')
    
    # 加载数据
    _, data_dir, results_dir = get_project_paths(dataset=args.dataset)
    print(f'\n加载数据: {data_dir}')
    
    if args.dataset in ('mimic', 'mimic_kt'):
        from data_utils import load_mimic_data
        max_p = args.max_patients if args.max_patients > 0 else None
        train_df, val_df, test_df = load_mimic_data(data_dir, max_patients=max_p, seed=args.seed)
    else:
        train_df, val_df, test_df = load_split_data(data_dir)
    print(f'训练集: {len(train_df):,} 条')
    print(f'验证集: {len(val_df):,} 条')
    print(f'测试集: {len(test_df):,} 条')
    
    # 构建样本
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    print(f'样本: 训练={len(train_samples):,}, 验证={len(val_samples):,}, 测试={len(test_samples):,}')
    
    train_loader = DataLoader(eGFRDataset(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(eGFRDataset(val_samples), batch_size=args.batch_size)
    test_loader = DataLoader(eGFRDataset(test_samples), batch_size=args.batch_size)
    
    # 运行所有变体
    all_results = []
    for variant in args.variants:
        set_seed(args.seed)
        try:
            result = run_experiment(
                variant, train_loader, val_loader, test_loader,
                args.hidden_size, args.lr, args.epochs, args.patience, device
            )
            all_results.append(result)
        except Exception as e:
            print(f'\n  [错误] {variant} 失败: {e}')
            import traceback
            traceback.print_exc()
    
    # 汇总对比
    print('\n' + '=' * 60)
    print('汇总对比')
    print('=' * 60)
    print(f'{"变体":<20} {"RMSE":>8} {"MAE":>8} {"R²":>8} {"参数":>8} {"时间(s)":>8}')
    print('-' * 60)
    
    # 按R²排序
    all_results.sort(key=lambda x: x['r2'], reverse=True)
    
    baseline_r2 = None
    for r in all_results:
        if r['variant'] == 'NTD_LSTM':
            baseline_r2 = r['r2']
            break
    
    for r in all_results:
        delta = ''
        if baseline_r2 is not None and r['variant'] != 'NTD_LSTM':
            diff = (r['r2'] - baseline_r2) * 100
            delta = f' ({diff:+.2f}%)'
        
        print(f'{r["variant"]:<20} {r["rmse"]:>8.4f} {r["mae"]:>8.4f} '
              f'{r["r2"]:>8.4f}{delta:<10} {r["params"]:>6,} {r["train_time"]:>8.1f}')
    
    print('\n完成!')


if __name__ == '__main__':
    main()
