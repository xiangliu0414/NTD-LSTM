"""
NTD-LSTM vs TD-LSTM vs T-LSTM 统计显著性检验
seed 0-100, 共101次独立运行, 3个模型
"""

import os
import sys
import random
import csv
import time
import numpy as np
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'models'))
from data_utils import get_project_paths, load_split_data, build_samples_with_intervals

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 解决Windows GBK编码问题
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== TD-LSTM ====================
class TDLSTMCell(nn.Module):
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

        decay = torch.sigmoid(self.W_decay(delta_t))
        c_decayed = c_prev * decay

        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))

        c = f * c_decayed + i * c_tilde
        h = o * torch.tanh(c)
        return h, c


class TDLSTMPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=48, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = TDLSTMCell(input_size, hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, output_size)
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


# ==================== NTD-LSTM ====================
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
    def __init__(self, input_size=2, hidden_size=48, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = NTDLSTMCell(input_size, hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, output_size)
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


# ==================== T-LSTM ====================
class TLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size

        self.W_i = nn.Linear(combined_size, hidden_size)
        self.W_f = nn.Linear(combined_size, hidden_size)
        self.W_o = nn.Linear(combined_size, hidden_size)
        self.W_c = nn.Linear(combined_size, hidden_size)
        self.W_decomp = nn.Linear(hidden_size, hidden_size)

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

        g = 1.0 / torch.log(torch.e + delta_t)
        c_short = torch.tanh(self.W_decomp(c_prev))
        c_long = c_prev - c_short
        c_short_adjusted = c_short * g
        c_star = c_long + c_short_adjusted

        combined = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        c_tilde = torch.tanh(self.W_c(combined))

        c = f * c_star + i * c_tilde
        h = o * torch.tanh(c)
        return h, c


class TLSTMPredictor(nn.Module):
    def __init__(self, input_size=2, hidden_size=48, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = TLSTMCell(input_size, hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + 1, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, output_size)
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


# ==================== Dataset ====================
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


# ==================== Training ====================
def train_and_evaluate(model, train_loader, val_loader, test_loader, device,
                       epochs=100, patience=10, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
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

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                ht = batch['hist_time'].to(device)
                hi = batch['hist_intervals'].to(device)
                hv = batch['hist_value'].to(device)
                qt = batch['query_time'].to(device)
                tgt = batch['target_value'].to(device)
                pred = model(ht, hi, hv, qt)
                val_loss += criterion(pred, tgt).item() * len(tgt)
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
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)
            pred = model(ht, hi, hv, qt)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(tgt.cpu().numpy().flatten())

    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)

    return rmse, mae, r2


def pairwise_test(vals_a, vals_b, metric_name, model_a_name, model_b_name, higher_better=True):
    """对两组结果进行配对统计检验"""
    diff = vals_a - vals_b
    t_stat, t_p = stats.ttest_rel(vals_a, vals_b)
    w_stat, w_p = stats.wilcoxon(vals_a, vals_b)
    d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else 0

    if higher_better:
        wins = int(np.sum(vals_a > vals_b))
    else:
        wins = int(np.sum(vals_a < vals_b))
    n = len(vals_a)

    return {
        'metric': metric_name,
        'model_a': model_a_name,
        'model_b': model_b_name,
        'mean_a': float(np.mean(vals_a)),
        'std_a': float(np.std(vals_a)),
        'mean_b': float(np.mean(vals_b)),
        'std_b': float(np.std(vals_b)),
        't_stat': float(t_stat),
        't_p': float(t_p),
        'w_stat': float(w_stat),
        'w_p': float(w_p),
        'cohens_d': float(d),
        'wins': wins,
        'total': n,
        'win_rate': wins / n * 100
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='3-model statistical test')
    parser.add_argument('--model', type=str, default='all',
                        choices=['TD_LSTM', 'NTD_LSTM', 'T_LSTM', 'all'],
                        help='Which model to run (default: all)')
    parser.add_argument('--n_runs', type=int, default=101,
                        help='Number of runs (default: 101)')
    args = parser.parse_args()

    if args.model == 'all':
        model_names = ['TD_LSTM', 'NTD_LSTM', 'T_LSTM']
    else:
        model_names = [args.model]
    n_runs = args.n_runs

    print('=' * 70)
    print(f'Statistical Test: {" vs ".join(model_names)}')
    print(f'seed 0-{n_runs-1}, {n_runs} runs')
    print('=' * 70)

    project_dir, data_dir, results_dir = get_project_paths()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load data
    train_df, val_df, test_df = load_split_data(data_dir)
    train_samples = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    print(f'Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}')

    train_dataset = eGFRDataset(train_samples)
    val_dataset = eGFRDataset(val_samples)
    test_dataset = eGFRDataset(test_samples)

    seeds = list(range(n_runs))  # 0, 1, 2, ..., n_runs-1
    results = {name: {'rmse': [], 'mae': [], 'r2': []} for name in model_names}
    per_run_rows = []

    print(f'\nRunning {n_runs} experiments x {len(model_names)} models...\n')
    t_start = time.time()

    for i, seed in enumerate(seeds):
        run_data = {'run': i + 1, 'seed': seed}

        for model_name in model_names:
            set_seed(seed)
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32)
            test_loader = DataLoader(test_dataset, batch_size=32)

            if model_name == 'TD_LSTM':
                model = TDLSTMPredictor(input_size=2, hidden_size=48).to(device)
            elif model_name == 'NTD_LSTM':
                model = NTDLSTMPredictor(input_size=2, hidden_size=48).to(device)
            elif model_name == 'T_LSTM':
                model = TLSTMPredictor(input_size=2, hidden_size=48).to(device)

            rmse, mae, r2 = train_and_evaluate(
                model, train_loader, val_loader, test_loader, device)

            results[model_name]['rmse'].append(rmse)
            results[model_name]['mae'].append(mae)
            results[model_name]['r2'].append(r2)

            run_data[f'{model_name}_rmse'] = round(rmse, 4)
            run_data[f'{model_name}_mae'] = round(mae, 4)
            run_data[f'{model_name}_r2'] = round(r2, 4)

        # Determine winners for this run
        r2s = {name: run_data[f'{name}_r2'] for name in model_names}
        winner = max(r2s, key=r2s.get)
        run_data['r2_winner'] = winner

        per_run_rows.append(run_data)

        elapsed = time.time() - t_start
        eta = elapsed / (i + 1) * (n_runs - i - 1)
        parts = ' '.join(f'{n.split("_")[0]}={run_data[f"{n}_r2"]:.4f}' for n in model_names)
        winner_str = f' | Winner: {winner}' if len(model_names) > 1 else ''
        print(f'Run {i+1:3d}/{n_runs} (seed={seed:3d}) | {parts}{winner_str} | '
              f'ETA: {eta/60:.1f}min', flush=True)

    total_time = time.time() - t_start
    print(f'\nTotal time: {total_time/60:.1f} min')

    # Save per-run CSV
    os.makedirs(results_dir, exist_ok=True)
    tag = '_'.join(model_names) if len(model_names) < 3 else '3model'
    csv_file = os.path.join(results_dir, f'{tag}_{n_runs}runs_per_run.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=per_run_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_run_rows)
    print(f'Per-run data saved to: {csv_file}')

    # Statistical analysis
    print('\n' + '=' * 70)
    print('Summary Statistics')
    print('=' * 70)

    for name in model_names:
        r2_arr = np.array(results[name]['r2'])
        rmse_arr = np.array(results[name]['rmse'])
        mae_arr = np.array(results[name]['mae'])
        print(f'\n{name}:')
        print(f'  R2:   {np.mean(r2_arr):.4f} +/- {np.std(r2_arr):.4f}  '
              f'[{np.min(r2_arr):.4f}, {np.max(r2_arr):.4f}]')
        print(f'  RMSE: {np.mean(rmse_arr):.4f} +/- {np.std(rmse_arr):.4f}')
        print(f'  MAE:  {np.mean(mae_arr):.4f} +/- {np.std(mae_arr):.4f}')

    # Pairwise comparisons (only if multiple models)
    if len(model_names) < 2:
        print('\nSingle model run - skipping pairwise tests.')
        result_file = os.path.join(results_dir, f'{tag}_{n_runs}runs_summary.txt')
        with open(result_file, 'w', encoding='utf-8') as f:
            for name in model_names:
                r2_arr = np.array(results[name]['r2'])
                rmse_arr = np.array(results[name]['rmse'])
                mae_arr = np.array(results[name]['mae'])
                f.write(f'{name} ({n_runs} runs)\n')
                f.write(f'R2:   {np.mean(r2_arr):.4f} +/- {np.std(r2_arr):.4f}\n')
                f.write(f'RMSE: {np.mean(rmse_arr):.4f} +/- {np.std(rmse_arr):.4f}\n')
                f.write(f'MAE:  {np.mean(mae_arr):.4f} +/- {np.std(mae_arr):.4f}\n')
        print(f'Summary saved to: {result_file}')
        return

    print('\n' + '=' * 70)
    print('Pairwise Statistical Tests')
    print('=' * 70)

    comparisons = [(a, b) for a in model_names for b in model_names if a != b and model_names.index(a) < model_names.index(b)]

    all_tests = []
    results_text = []
    results_text.append(f'3-Model Statistical Test Results ({n_runs} runs)\n')
    results_text.append('=' * 60 + '\n\n')

    for model_a, model_b in comparisons:
        print(f'\n--- {model_a} vs {model_b} ---')
        results_text.append(f'{model_a} vs {model_b}\n')
        results_text.append('-' * 40 + '\n')

        for metric in ['r2', 'rmse', 'mae']:
            a_vals = np.array(results[model_a][metric])
            b_vals = np.array(results[model_b][metric])
            higher_better = (metric == 'r2')

            test_result = pairwise_test(
                a_vals, b_vals, metric, model_a, model_b, higher_better)
            all_tests.append(test_result)

            sig = ' *' if test_result['t_p'] < 0.05 else ''
            sig2 = ' **' if test_result['t_p'] < 0.01 else sig
            sig3 = ' ***' if test_result['t_p'] < 0.001 else sig2

            print(f'  {metric.upper()}: {model_a}={test_result["mean_a"]:.4f}+/-{test_result["std_a"]:.4f} '
                  f'vs {model_b}={test_result["mean_b"]:.4f}+/-{test_result["std_b"]:.4f}')
            print(f'    t={test_result["t_stat"]:.3f}, p={test_result["t_p"]:.4f}{sig3} | '
                  f'W={test_result["w_stat"]:.1f}, p={test_result["w_p"]:.4f} | '
                  f'd={test_result["cohens_d"]:.3f} | '
                  f'win={test_result["wins"]}/{test_result["total"]} ({test_result["win_rate"]:.0f}%)')

            results_text.append(
                f'  {metric.upper()}: {model_a}={test_result["mean_a"]:.4f}+/-{test_result["std_a"]:.4f} '
                f'vs {model_b}={test_result["mean_b"]:.4f}+/-{test_result["std_b"]:.4f}\n')
            results_text.append(
                f'    t={test_result["t_stat"]:.3f}, p={test_result["t_p"]:.4f}{sig3} | '
                f'Wilcoxon p={test_result["w_p"]:.4f} | '
                f'd={test_result["cohens_d"]:.3f} | '
                f'win={test_result["wins"]}/{test_result["total"]}\n')

        results_text.append('\n')

    # Overall winner count
    print('\n' + '=' * 70)
    print('Overall R2 Winner Count')
    print('=' * 70)
    results_text.append('Overall R2 Winner Count\n')
    results_text.append('-' * 40 + '\n')
    for name in model_names:
        count = sum(1 for r in per_run_rows if r['r2_winner'] == name)
        pct = count / n_runs * 100
        print(f'  {name}: {count}/{n_runs} ({pct:.1f}%)')
        results_text.append(f'  {name}: {count}/{n_runs} ({pct:.1f}%)\n')

    # Save summary
    result_file = os.path.join(results_dir, f'{tag}_{n_runs}runs_summary.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.writelines(results_text)
    print(f'\nSummary saved to: {result_file}')


if __name__ == '__main__':
    main()
