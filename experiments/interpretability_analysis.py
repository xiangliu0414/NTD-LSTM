"""
NTD-LSTM 可解释性分析实验 (Section 5.9)

实验内容:
  5.9.1 学习到的衰减函数可视化 (Learned Decay Function Visualization)
  5.9.2 门控动态案例分析 (Gate Dynamics Case Study)
  5.9.3 时间间隔敏感性实验 (Time Interval Sensitivity Experiment)

运行方式:
  python interpretability_analysis.py              # 全部实验
  python interpretability_analysis.py --exp 1      # 仅5.9.1
  python interpretability_analysis.py --exp 2      # 仅5.9.2
  python interpretability_analysis.py --exp 3      # 仅5.9.3
  python interpretability_analysis.py --skip_train # 跳过训练(使用已保存模型)
"""

import os
import sys
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'models'))
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from NTD_LSTM import NTDLSTMCell, NTDLSTMPredictor, eGFRDataset


# ============================================================
# 工具函数
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ============================================================
# 训练 / 加载模型
# ============================================================

def train_and_save_model(args, save_path):
    """训练NTD-LSTM并保存最优模型"""
    set_seed(args.seed)
    device = get_device()

    _, data_dir, _ = get_project_paths()
    train_df, val_df, test_df = load_split_data(data_dir)
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)

    train_loader = DataLoader(eGFRDataset(train_samples), batch_size=32, shuffle=True)
    val_loader = DataLoader(eGFRDataset(val_samples), batch_size=32)
    test_loader = DataLoader(eGFRDataset(test_samples), batch_size=32)

    model = NTDLSTMPredictor(input_size=2, hidden_size=48).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    print('[Train] Training NTD-LSTM on KT-924...')
    for epoch in range(1, 101):
        model.train()
        total_loss = 0
        for batch in train_loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)
            optimizer.zero_grad()
            pred = model(ht, hi, hv, qt)
            loss = criterion(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(tgt)
        train_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss_total = 0
        with torch.no_grad():
            for batch in val_loader:
                ht = batch['hist_time'].to(device)
                hi = batch['hist_intervals'].to(device)
                hv = batch['hist_value'].to(device)
                qt = batch['query_time'].to(device)
                tgt = batch['target_value'].to(device)
                pred = model(ht, hi, hv, qt)
                val_loss_total += criterion(pred, tgt).item() * len(tgt)
        val_loss = val_loss_total / len(val_loader.dataset)
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f'  Epoch {epoch}/100 | Train: {train_loss:.4f} | Val: {val_loss:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f'  Early stop at Epoch {epoch}')
                break

    if best_state:
        model.load_state_dict(best_state)

    # Test
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)
            pred = model(ht, hi, hv, qt)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(tgt.cpu().numpy().flatten())
    r2 = r2_score(all_targets, all_preds)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    print(f'[Train] Test R2={r2:.4f}, RMSE={rmse:.4f}')

    torch.save(best_state, save_path)
    print(f'[Train] Model saved to {save_path}')
    return model


def load_model(save_path, device):
    """加载已保存的NTD-LSTM模型"""
    model = NTDLSTMPredictor(input_size=2, hidden_size=48).to(device)
    state = torch.load(save_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f'[Load] Model loaded from {save_path}')
    return model


# ============================================================
# 5.9.1 学习到的衰减函数可视化
# ============================================================

def exp_decay_function_visualization(model, fig_dir):
    """
    提取 W_decay 的权重和偏置，绘制各隐藏维度的衰减曲线 d(Δt)。
    """
    print('\n' + '=' * 70)
    print('[Exp 5.9.1] Learned Decay Function Visualization')
    print('=' * 70)

    # 提取参数
    W_d = model.cell.W_decay.weight.detach().cpu().numpy().flatten()  # (hidden_size,)
    b_d = model.cell.W_decay.bias.detach().cpu().numpy().flatten()    # (hidden_size,)
    hidden_size = len(W_d)

    print(f'  hidden_size = {hidden_size}')
    print(f'  W_d: min={W_d.min():.4f}, max={W_d.max():.4f}, mean={W_d.mean():.4f}')
    print(f'  b_d: min={b_d.min():.4f}, max={b_d.max():.4f}, mean={b_d.mean():.4f}')
    n_neg = np.sum(W_d < 0)
    n_pos = np.sum(W_d >= 0)
    print(f'  W_d < 0 (decreasing decay): {n_neg}/{hidden_size} ({100*n_neg/hidden_size:.1f}%)')
    print(f'  W_d >= 0 (increasing/flat) : {n_pos}/{hidden_size} ({100*n_pos/hidden_size:.1f}%)')

    # 生成 Δt 范围
    delta_t = np.linspace(0, 365, 500)
    log_dt = np.log1p(delta_t)  # log(1 + Δt)

    # 计算各维度的衰减值
    # d(Δt) = sigmoid(W_d * log(1+Δt) + b_d)
    decay_curves = 1.0 / (1.0 + np.exp(-(W_d[:, None] * log_dt[None, :] + b_d[:, None])))

    # --- Figure 8a: 所有维度的衰减曲线 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    for dim in range(hidden_size):
        color = 'steelblue' if W_d[dim] < 0 else 'coral'
        alpha = 0.3
        ax.plot(delta_t, decay_curves[dim], color=color, alpha=alpha, linewidth=0.8)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='d=0.5')
    # 添加图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='steelblue', lw=2, label=f'$W_d < 0$ (decay, n={n_neg})'),
        Line2D([0], [0], color='coral', lw=2, label=f'$W_d \\geq 0$ (growth, n={n_pos})'),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=10)
    ax.set_xlabel('$\\Delta t$ (days)', fontsize=12)
    ax.set_ylabel('Decay gate $d_t$', fontsize=12)
    ax.set_title('(a) All hidden dimensions', fontsize=13)
    ax.set_xlim(0, 365)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # --- Figure 8b: W_d 直方图 ---
    ax = axes[1]
    ax.hist(W_d, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, label='$W_d = 0$')
    ax.set_xlabel('$W_d$ value', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('(b) Distribution of $W_d$', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Figure 8c: 代表性维度 (最负/最正/中位数) ---
    ax = axes[2]
    sorted_idx = np.argsort(W_d)
    representative = {
        f'Most negative ($W_d$={W_d[sorted_idx[0]]:.2f})': sorted_idx[0],
        f'Median ($W_d$={W_d[sorted_idx[hidden_size//2]]:.2f})': sorted_idx[hidden_size // 2],
        f'Most positive ($W_d$={W_d[sorted_idx[-1]]:.2f})': sorted_idx[-1],
    }
    colors = ['#1f77b4', '#2ca02c', '#d62728']
    for (label, dim), c in zip(representative.items(), colors):
        ax.plot(delta_t, decay_curves[dim], label=label, linewidth=2, color=c)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('$\\Delta t$ (days)', fontsize=12)
    ax.set_ylabel('Decay gate $d_t$', fontsize=12)
    ax.set_title('(c) Representative dimensions', fontsize=13)
    ax.legend(fontsize=9, loc='best')
    ax.set_xlim(0, 365)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(fig_dir, 'fig8_decay_function.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    save_path_pdf = os.path.join(fig_dir, 'fig8_decay_function.pdf')
    plt.savefig(save_path_pdf, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {save_path}')
    print(f'  Saved: {save_path_pdf}')

    # 保存参数统计
    stats_path = os.path.join(fig_dir, 'exp591_decay_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write('=== Exp 5.9.1: Decay Gate Parameter Statistics ===\n\n')
        f.write(f'hidden_size = {hidden_size}\n')
        f.write(f'W_d: min={W_d.min():.6f}, max={W_d.max():.6f}, mean={W_d.mean():.6f}, std={W_d.std():.6f}\n')
        f.write(f'b_d: min={b_d.min():.6f}, max={b_d.max():.6f}, mean={b_d.mean():.6f}, std={b_d.std():.6f}\n')
        f.write(f'\nW_d < 0 (decreasing): {n_neg}/{hidden_size} ({100*n_neg/hidden_size:.1f}%)\n')
        f.write(f'W_d >= 0 (increasing): {n_pos}/{hidden_size} ({100*n_pos/hidden_size:.1f}%)\n')
        f.write(f'\nPer-dimension W_d values:\n')
        for i in range(hidden_size):
            f.write(f'  dim {i:2d}: W_d={W_d[i]:+.6f}, b_d={b_d[i]:+.6f}\n')
    print(f'  Saved: {stats_path}')


# ============================================================
# 5.9.2 门控动态案例分析
# ============================================================

class NTDLSTMCellWithGateCapture(nn.Module):
    """修改版NTD-LSTM Cell，记录每一步的门控值"""

    def __init__(self, cell: NTDLSTMCell):
        super().__init__()
        self.cell = cell
        self.gate_history = []

    def reset_history(self):
        self.gate_history = []

    def forward(self, x, h_prev, c_prev, delta_t):
        batch_size = x.size(0)
        device = x.device
        hs = self.cell.hidden_size

        if h_prev is None:
            h_prev = torch.zeros(batch_size, hs, device=device)
        if c_prev is None:
            c_prev = torch.zeros(batch_size, hs, device=device)

        log_delta_t = torch.log1p(delta_t)
        decay = torch.sigmoid(self.cell.W_decay(log_delta_t))
        c_decayed = c_prev * decay

        combined = torch.cat([x, h_prev], dim=-1)
        i_gate = torch.sigmoid(self.cell.W_i(combined))
        f_gate = torch.sigmoid(self.cell.W_f(combined))
        o_gate = torch.sigmoid(self.cell.W_o(combined))
        c_tilde = torch.tanh(self.cell.W_c(combined))

        c = f_gate * c_decayed + i_gate * c_tilde
        h = o_gate * torch.tanh(c)

        self.gate_history.append({
            'decay': decay.detach().cpu().numpy(),
            'forget': f_gate.detach().cpu().numpy(),
            'input': i_gate.detach().cpu().numpy(),
            'output': o_gate.detach().cpu().numpy(),
            'cell_state': c.detach().cpu().numpy(),
            'hidden_state': h.detach().cpu().numpy(),
            'delta_t': delta_t.detach().cpu().numpy(),
        })

        return h, c


def find_representative_patients(test_samples):
    """从测试集中选择3类代表性患者: 稳定、改善、恶化"""
    best_stable = (None, float('inf'))
    best_improving = (None, 0)
    best_deteriorating = (None, 0)

    for s in test_samples:
        vals = s['hist_value']
        mean_val = vals.mean()
        val_range = vals.max() - vals.min()
        trend = vals[-1] - vals[0]

        # 稳定: 均值在20-100，变化范围小
        if 20 < mean_val < 100 and val_range < 20:
            if val_range < best_stable[1]:
                best_stable = (s, val_range)

        # 改善: eGFR上升 > 5
        if trend > 5 and trend > best_improving[1]:
            best_improving = (s, trend)

        # 恶化: eGFR下降 > 5
        if trend < -5 and abs(trend) > abs(best_deteriorating[1]):
            best_deteriorating = (s, trend)

    results = {}
    if best_stable[0] is not None:
        results['Stable'] = best_stable[0]
    if best_improving[0] is not None:
        results['Improving'] = best_improving[0]
    if best_deteriorating[0] is not None:
        results['Deteriorating'] = best_deteriorating[0]

    return results


def exp_gate_dynamics(model, fig_dir):
    """
    选择3类代表性患者，可视化逐步门控演化。
    """
    print('\n' + '=' * 70)
    print('[Exp 5.9.2] Gate Dynamics Case Study')
    print('=' * 70)

    device = get_device()
    _, data_dir, _ = get_project_paths()
    _, _, test_df = load_split_data(data_dir)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)

    patients = find_representative_patients(test_samples)
    if not patients:
        print('  WARNING: No representative patients found. Skipping.')
        return

    print(f'  Found {len(patients)} representative patients: {list(patients.keys())}')

    # 创建带gate capture的模型
    capture_cell = NTDLSTMCellWithGateCapture(model.cell)
    model_copy = model
    model_copy.eval()

    n_patients = len(patients)
    fig, axes = plt.subplots(n_patients, 3, figsize=(18, 5 * n_patients))
    if n_patients == 1:
        axes = axes[np.newaxis, :]

    for row, (ptype, sample) in enumerate(patients.items()):
        # 准备输入
        ht = torch.tensor(sample['hist_time'], dtype=torch.float32).unsqueeze(0).to(device)
        hi = torch.tensor(sample['hist_intervals'], dtype=torch.float32).unsqueeze(0).to(device)
        hv = torch.tensor(sample['hist_value'], dtype=torch.float32).unsqueeze(0).to(device)
        qt = torch.tensor(sample['query_time'], dtype=torch.float32).unsqueeze(0).to(device)

        seq_len = ht.size(1)

        # 手动前向传播，记录门控
        capture_cell.reset_history()
        h, c = None, None
        with torch.no_grad():
            for t in range(seq_len):
                x_t = torch.stack([ht[:, t], hv[:, t]], dim=-1)
                delta_t = hi[:, t:t + 1]
                h, c = capture_cell(x_t, h, c, delta_t)

        # 提取门控值 (取所有维度的均值)
        decay_vals = [g['decay'][0].mean() for g in capture_cell.gate_history]
        forget_vals = [g['forget'][0].mean() for g in capture_cell.gate_history]
        cell_norms = [np.linalg.norm(g['cell_state'][0]) for g in capture_cell.gate_history]
        delta_ts = [g['delta_t'][0, 0] for g in capture_cell.gate_history]
        egfr_vals = sample['hist_value']

        steps = list(range(1, seq_len + 1))

        print(f'\n  [{ptype}] eGFR: {egfr_vals}, dt: {sample["hist_intervals"]}')
        print(f'    Decay gate (mean): {[f"{v:.3f}" for v in decay_vals]}')
        print(f'    Forget gate (mean): {[f"{v:.3f}" for v in forget_vals]}')

        # --- 子图1: 时间衰减门 + 遗忘门 ---
        ax = axes[row, 0]
        ax.plot(steps, decay_vals, 'o-', color='#1f77b4', linewidth=2, markersize=8, label='Decay gate $d_t$')
        ax.plot(steps, forget_vals, 's-', color='#ff7f0e', linewidth=2, markersize=8, label='Forget gate $f_t$')
        ax.set_xlabel('Time step', fontsize=11)
        ax.set_ylabel('Gate value (mean)', fontsize=11)
        ax.set_title(f'{ptype}: Gates', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(steps)
        ax.grid(True, alpha=0.3)

        # --- 子图2: Cell state norm ---
        ax = axes[row, 1]
        ax.plot(steps, cell_norms, 'D-', color='#2ca02c', linewidth=2, markersize=8)
        ax.set_xlabel('Time step', fontsize=11)
        ax.set_ylabel('$\\|c_t\\|_2$', fontsize=11)
        ax.set_title(f'{ptype}: Cell state norm', fontsize=12, fontweight='bold')
        ax.set_xticks(steps)
        ax.grid(True, alpha=0.3)

        # --- 子图3: eGFR + Δt ---
        ax = axes[row, 2]
        ax.plot(steps, egfr_vals, 'o-', color='#d62728', linewidth=2, markersize=8, label='eGFR')
        ax.set_xlabel('Time step', fontsize=11)
        ax.set_ylabel('eGFR (mL/min/1.73m²)', fontsize=11, color='#d62728')
        ax.tick_params(axis='y', labelcolor='#d62728')
        ax2 = ax.twinx()
        ax2.bar(steps, delta_ts, alpha=0.3, color='gray', label='$\\Delta t$ (days)')
        ax2.set_ylabel('$\\Delta t$ (days)', fontsize=11, color='gray')
        ax2.tick_params(axis='y', labelcolor='gray')
        ax.set_title(f'{ptype}: eGFR & $\\Delta t$', fontsize=12, fontweight='bold')
        ax.set_xticks(steps)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(fig_dir, 'fig9_gate_dynamics.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    save_path_pdf = os.path.join(fig_dir, 'fig9_gate_dynamics.pdf')
    plt.savefig(save_path_pdf, bbox_inches='tight')
    plt.close()
    print(f'\n  Saved: {save_path}')
    print(f'  Saved: {save_path_pdf}')


# ============================================================
# 5.9.3 时间间隔敏感性实验
# ============================================================

def exp_time_sensitivity(model, fig_dir):
    """
    Controlled experiment: take real test samples, fix hist_time/query_time/hist_value,
    only replace hist_intervals with uniform values to isolate the decay gate's effect.
    Baseline: intervals=0 (decay gate receives log(1+0)=0, so d=sigmoid(b_d), constant).
    """
    print('\n' + '=' * 70)
    print('[Exp 5.9.3] Time Interval Sensitivity Experiment')
    print('=' * 70)

    device = get_device()
    model.eval()

    # Load test data to get real samples
    _, data_dir, _ = get_project_paths()
    _, _, test_df = load_split_data(data_dir)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)

    # Uniform interval values to sweep
    delta_t_values = np.array([0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 180, 365],
                              dtype=np.float32)

    # Run over multiple real test samples and average the effect
    n_samples_to_use = min(200, len(test_samples))
    rng = np.random.RandomState(42)
    sample_indices = rng.choice(len(test_samples), n_samples_to_use, replace=False)

    all_pred_diffs = []  # For each sample: pred(dt) - pred(dt=0)

    for idx in sample_indices:
        s = test_samples[idx]
        # Fix these throughout the sweep
        ht = torch.tensor(s['hist_time'], dtype=torch.float32).unsqueeze(0).to(device)
        hv = torch.tensor(s['hist_value'], dtype=torch.float32).unsqueeze(0).to(device)
        qt = torch.tensor(s['query_time'], dtype=torch.float32).unsqueeze(0).to(device)

        preds_for_this_sample = []
        for dt in delta_t_values:
            # Replace intervals with uniform value, keep everything else fixed
            hi = torch.full((1, 5), dt, dtype=torch.float32).to(device)
            hi[0, 0] = 0.0  # First step interval is always 0

            with torch.no_grad():
                pred = model(ht, hi, hv, qt)
            preds_for_this_sample.append(pred.cpu().item())

        preds_arr = np.array(preds_for_this_sample)
        # Difference relative to dt=0 (baseline)
        all_pred_diffs.append(preds_arr - preds_arr[0])

    all_pred_diffs = np.array(all_pred_diffs)  # (n_samples, n_dt_values)
    mean_diff = all_pred_diffs.mean(axis=0)
    std_diff = all_pred_diffs.std(axis=0)

    # Also compute mean absolute predictions for reference
    all_abs_preds = []
    for idx in sample_indices:
        s = test_samples[idx]
        ht = torch.tensor(s['hist_time'], dtype=torch.float32).unsqueeze(0).to(device)
        hv = torch.tensor(s['hist_value'], dtype=torch.float32).unsqueeze(0).to(device)
        qt = torch.tensor(s['query_time'], dtype=torch.float32).unsqueeze(0).to(device)
        # Original intervals
        hi = torch.tensor(s['hist_intervals'], dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(ht, hi, hv, qt)
        all_abs_preds.append(pred.cpu().item())
    mean_orig_pred = np.mean(all_abs_preds)

    # Print results
    print(f'\n  Averaged over {n_samples_to_use} test samples')
    print(f'  Mean original prediction (with real intervals): {mean_orig_pred:.2f}')
    print(f'\n  {"dt (days)":>10s} | {"mean diff":>10s} | {"std":>8s}')
    print(f'  {"-" * 35}')
    for i, dt in enumerate(delta_t_values):
        print(f'  {dt:>10.0f} | {mean_diff[i]:>+10.4f} | {std_diff[i]:>8.4f}')

    # Key statistics
    idx_1 = list(delta_t_values).index(1) if 1 in delta_t_values else 1
    idx_30 = list(delta_t_values).index(30) if 30 in delta_t_values else None
    idx_365 = list(delta_t_values).index(365) if 365 in delta_t_values else -1
    if idx_30 is not None:
        print(f'\n  dt: 0->1 day, mean delta = {mean_diff[idx_1]-mean_diff[0]:+.4f}')
        print(f'  dt: 1->30 days, mean delta = {mean_diff[idx_30]-mean_diff[idx_1]:+.4f}')
        print(f'  dt: 30->365 days, mean delta = {mean_diff[idx_365]-mean_diff[idx_30]:+.4f}')
    print(f'  dt: 0->365 days, total mean delta = {mean_diff[idx_365]-mean_diff[0]:+.4f}')

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Mean prediction difference vs dt
    ax = axes[0]
    ax.plot(delta_t_values, mean_diff, 'o-', color='#1f77b4', linewidth=2, markersize=8)
    ax.fill_between(delta_t_values, mean_diff - std_diff, mean_diff + std_diff,
                     alpha=0.2, color='#1f77b4')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Uniform $\\Delta t$ (days)', fontsize=12)
    ax.set_ylabel('$\\Delta$ Predicted eGFR (vs. $\\Delta t$=0)', fontsize=12)
    ax.set_title('(a) Mean prediction change vs. interval', fontsize=13)
    ax.grid(True, alpha=0.3)

    # (b) Distribution of prediction differences at key intervals
    ax = axes[1]
    key_dts = [1, 7, 30, 90, 365]
    key_indices = [list(delta_t_values).index(d) for d in key_dts if d in delta_t_values]
    key_labels = [f'{int(delta_t_values[i])}d' for i in key_indices]
    box_data = [all_pred_diffs[:, i] for i in key_indices]
    bp = ax.boxplot(box_data, labels=key_labels, patch_artist=True,
                    boxprops=dict(facecolor='#1f77b4', alpha=0.4),
                    medianprops=dict(color='#d62728', linewidth=2))
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Uniform $\\Delta t$', fontsize=12)
    ax.set_ylabel('$\\Delta$ Predicted eGFR (vs. $\\Delta t$=0)', fontsize=12)
    ax.set_title('(b) Distribution at key intervals', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = os.path.join(fig_dir, 'fig10_time_sensitivity.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    save_path_pdf = os.path.join(fig_dir, 'fig10_time_sensitivity.pdf')
    plt.savefig(save_path_pdf, bbox_inches='tight')
    plt.close()
    print(f'\n  Saved: {save_path}')
    print(f'  Saved: {save_path_pdf}')

    # Save data
    data_path = os.path.join(fig_dir, 'exp593_sensitivity_data.txt')
    with open(data_path, 'w', encoding='utf-8') as f:
        f.write('=== Exp 5.9.3: Time Interval Sensitivity (Controlled) ===\n\n')
        f.write(f'Design: Fix hist_time/query_time/hist_value from real test samples.\n')
        f.write(f'Only replace hist_intervals with uniform values.\n')
        f.write(f'Averaged over {n_samples_to_use} test samples.\n\n')
        f.write(f'{"delta_t":>10s}\t{"mean_diff":>12s}\t{"std_diff":>12s}\n')
        for i, dt in enumerate(delta_t_values):
            f.write(f'{dt:>10.0f}\t{mean_diff[i]:>+12.4f}\t{std_diff[i]:>12.4f}\n')
        if idx_30 is not None:
            f.write(f'\ndt 0->1 day: {mean_diff[idx_1]-mean_diff[0]:+.4f}\n')
            f.write(f'dt 1->30 days: {mean_diff[idx_30]-mean_diff[idx_1]:+.4f}\n')
            f.write(f'dt 30->365 days: {mean_diff[idx_365]-mean_diff[idx_30]:+.4f}\n')
        f.write(f'dt 0->365 days total: {mean_diff[idx_365]-mean_diff[0]:+.4f}\n')
    print(f'  Saved: {data_path}')


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='NTD-LSTM Interpretability Analysis (Section 5.9)')
    parser.add_argument('--exp', type=int, default=0, help='Run specific exp (1/2/3), 0=all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip_train', action='store_true', help='Skip training, load saved model')
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()

    # 路径
    project_dir, _, results_dir = get_project_paths()
    model_path = os.path.join(results_dir, 'best_NTD_LSTM_KT924.pth')
    fig_dir = ensure_dir(os.path.join(results_dir, 'interpretability'))

    print('=' * 70)
    print('NTD-LSTM Interpretability Analysis (Section 5.9)')
    print('=' * 70)
    print(f'Device: {device}')
    print(f'Model path: {model_path}')
    print(f'Output dir: {fig_dir}')

    # 训练或加载模型
    if args.skip_train and os.path.exists(model_path):
        model = load_model(model_path, device)
    else:
        if os.path.exists(model_path):
            print(f'[Info] Found existing model at {model_path}, loading...')
            model = load_model(model_path, device)
        else:
            model = train_and_save_model(args, model_path)
            model = model.to(device)
    model.eval()

    # 运行实验
    if args.exp == 0 or args.exp == 1:
        exp_decay_function_visualization(model, fig_dir)

    if args.exp == 0 or args.exp == 2:
        exp_gate_dynamics(model, fig_dir)

    if args.exp == 0 or args.exp == 3:
        exp_time_sensitivity(model, fig_dir)

    print('\n' + '=' * 70)
    print('All experiments completed!')
    print(f'Figures saved to: {fig_dir}')
    print('=' * 70)


if __name__ == '__main__':
    main()
