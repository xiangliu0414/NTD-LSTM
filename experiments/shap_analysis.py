"""
SHAP Analysis for NTD-LSTM eGFR Prediction Model
Generates SHAP feature importance plots for interpretability analysis.

Features (16 total, flattened from sequential input):
  - hist_time_1..5:      Cumulative days from first observation
  - hist_intervals_1..5: Time interval (days) between consecutive measurements
  - hist_value_1..5:     Historical eGFR values
  - query_time:          Prediction target time point (days from base)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, 'models'))
sys.path.insert(0, os.path.join(PROJECT_DIR, 'mymodel'))

from data_utils import load_split_data, build_samples_with_intervals
from NTD_LSTM import NTDLSTMPredictor

# ── config ──
DATA_DIR = os.path.join(PROJECT_DIR, 'data', 'sh')
MODEL_PATH = os.path.join(PROJECT_DIR, 'results', 'best_NTD_LSTM_KT924.pth')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'results', 'shap')
os.makedirs(OUTPUT_DIR, exist_ok=True)

HIDDEN_SIZE = 48
INPUT_LEN = 5
DEVICE = 'cpu'  # SHAP KernelExplainer works on CPU

FEATURE_NAMES = (
    [f'Time_t{i}' for i in range(1, INPUT_LEN + 1)] +
    [f'Interval_t{i}' for i in range(1, INPUT_LEN + 1)] +
    [f'eGFR_t{i}' for i in range(1, INPUT_LEN + 1)] +
    ['Query_time']
)

# ── Load model ──
print('Loading model...')
model = NTDLSTMPredictor(input_size=2, hidden_size=HIDDEN_SIZE).to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.eval()
print(f'  Model loaded from {MODEL_PATH}')

# ── Load data ──
print('Loading data...')
train_df, val_df, test_df = load_split_data(DATA_DIR)
test_samples = build_samples_with_intervals(test_df, input_len=INPUT_LEN, pred_len=1)
train_samples = build_samples_with_intervals(train_df, input_len=INPUT_LEN, pred_len=1)
print(f'  Test samples: {len(test_samples)}, Train samples: {len(train_samples)}')


def samples_to_flat(samples):
    """Convert sample dicts to a flat 2D numpy array (N, 16)."""
    rows = []
    for s in samples:
        row = np.concatenate([
            s['hist_time'],       # 5
            s['hist_intervals'],  # 5
            s['hist_value'],      # 5
            s['query_time'],      # 1
        ])
        rows.append(row)
    return np.array(rows, dtype=np.float32)


def predict_from_flat(X_flat):
    """Predict function for SHAP: flat array -> predictions."""
    X_flat = np.atleast_2d(X_flat).astype(np.float32)
    n = X_flat.shape[0]
    preds = []
    with torch.no_grad():
        for i in range(n):
            row = X_flat[i]
            ht = torch.tensor(row[0:5]).unsqueeze(0)
            hi = torch.tensor(row[5:10]).unsqueeze(0)
            hv = torch.tensor(row[10:15]).unsqueeze(0)
            qt = torch.tensor(row[15:16]).unsqueeze(0)
            pred = model(ht, hi, hv, qt)
            preds.append(pred.item())
    return np.array(preds)


# ── Prepare data ──
print('Preparing feature matrices...')
X_test = samples_to_flat(test_samples)
X_train = samples_to_flat(train_samples)

# Use a subset of training data as background for KernelExplainer
np.random.seed(42)
bg_size = min(100, len(X_train))
bg_idx = np.random.choice(len(X_train), bg_size, replace=False)
X_background = X_train[bg_idx]

# Use a subset of test data for explanation (KernelExplainer is slow)
explain_size = min(200, len(X_test))
explain_idx = np.random.choice(len(X_test), explain_size, replace=False)
X_explain = X_test[explain_idx]

print(f'  Background: {bg_size}, Explain: {explain_size}')

# ── SHAP KernelExplainer ──
print('Running SHAP KernelExplainer (this may take several minutes)...')
explainer = shap.KernelExplainer(predict_from_flat, X_background)
shap_values = explainer.shap_values(X_explain, nsamples=128, silent=True)
print('  SHAP values computed.')

# ── Save raw SHAP values ──
np.savez(
    os.path.join(OUTPUT_DIR, 'shap_values.npz'),
    shap_values=shap_values,
    X_explain=X_explain,
    feature_names=FEATURE_NAMES,
)
print(f'  Raw SHAP values saved to {OUTPUT_DIR}/shap_values.npz')

# ══════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ── 1. Bar plot: mean |SHAP| per feature ──
print('Generating SHAP bar plot...')
fig, ax = plt.subplots(figsize=(8, 6))
shap.summary_plot(
    shap_values, X_explain,
    feature_names=FEATURE_NAMES,
    plot_type='bar',
    show=False,
    max_display=16,
)
plt.title('SHAP Feature Importance (mean |SHAP value|)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_bar.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_bar.pdf'), bbox_inches='tight')
plt.close()
print('  shap_bar.png saved.')

# ── 2. Beeswarm plot ──
print('Generating SHAP beeswarm plot...')
fig, ax = plt.subplots(figsize=(8, 6))
shap.summary_plot(
    shap_values, X_explain,
    feature_names=FEATURE_NAMES,
    show=False,
    max_display=16,
)
plt.title('SHAP Summary (Beeswarm)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_beeswarm.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_beeswarm.pdf'), bbox_inches='tight')
plt.close()
print('  shap_beeswarm.png saved.')

# ── 3. Grouped feature importance (by category) ──
print('Generating grouped feature importance...')
mean_abs_shap = np.abs(shap_values).mean(axis=0)

groups = {
    'eGFR values': list(range(10, 15)),       # hist_value_1..5
    'Time intervals': list(range(5, 10)),      # hist_intervals_1..5
    'Cumulative time': list(range(0, 5)),      # hist_time_1..5
    'Query time': [15],                        # query_time
}

group_importance = {}
for name, indices in groups.items():
    group_importance[name] = mean_abs_shap[indices].sum()

# Sort
sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
g_names = [g[0] for g in sorted_groups]
g_vals = [g[1] for g in sorted_groups]

colors = ['#2ECC71', '#45B7D1', '#FF6B6B', '#F39C12']
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(range(len(g_names)), g_vals, color=colors, edgecolor='#333', linewidth=0.8, height=0.5)
ax.set_yticks(range(len(g_names)))
ax.set_yticklabels(g_names, fontsize=11)
ax.set_xlabel('Sum of mean |SHAP value|', fontsize=11)
ax.set_title('Feature Group Importance', fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')

for bar, val in zip(bars, g_vals):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_group_importance.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_group_importance.pdf'), bbox_inches='tight')
plt.close()
print('  shap_group_importance.png saved.')

# ── 4. Temporal importance (how SHAP changes across time steps) ──
print('Generating temporal importance plot...')
time_steps = list(range(1, INPUT_LEN + 1))
egfr_shap = [mean_abs_shap[10 + i] for i in range(INPUT_LEN)]
interval_shap = [mean_abs_shap[5 + i] for i in range(INPUT_LEN)]
cumtime_shap = [mean_abs_shap[0 + i] for i in range(INPUT_LEN)]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(time_steps, egfr_shap, 'o-', color='#2ECC71', linewidth=2, markersize=8, label='eGFR value')
ax.plot(time_steps, interval_shap, 's-', color='#45B7D1', linewidth=2, markersize=8, label='Time interval')
ax.plot(time_steps, cumtime_shap, '^-', color='#FF6B6B', linewidth=2, markersize=8, label='Cumulative time')

ax.set_xlabel('Time Step (1=oldest, 5=most recent)', fontsize=11)
ax.set_ylabel('Mean |SHAP value|', fontsize=11)
ax.set_title('Feature Importance Across Time Steps', fontsize=12, fontweight='bold')
ax.set_xticks(time_steps)
ax.legend(fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_temporal.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_temporal.pdf'), bbox_inches='tight')
plt.close()
print('  shap_temporal.png saved.')

# ── 5. Dependence plot for top feature ──
print('Generating SHAP dependence plots...')
top_feature_idx = np.argmax(mean_abs_shap)
fig, ax = plt.subplots(figsize=(7, 4.5))
shap.dependence_plot(
    top_feature_idx, shap_values, X_explain,
    feature_names=FEATURE_NAMES,
    show=False,
    ax=ax,
)
ax.set_title(f'SHAP Dependence: {FEATURE_NAMES[top_feature_idx]}', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_dependence_top.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_dependence_top.pdf'), bbox_inches='tight')
plt.close()
print('  shap_dependence_top.png saved.')

# ── 6. Combined figure for paper ──
print('Generating combined SHAP figure for paper...')
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel (a): Bar plot
ax = axes[0]
sorted_idx = np.argsort(mean_abs_shap)[::-1]
top_n = 10
top_idx = sorted_idx[:top_n][::-1]
ax.barh(range(top_n), mean_abs_shap[top_idx], color='#2ECC71', edgecolor='#333', linewidth=0.6, height=0.6)
ax.set_yticks(range(top_n))
ax.set_yticklabels([FEATURE_NAMES[i] for i in top_idx], fontsize=9)
ax.set_xlabel('Mean |SHAP value|', fontsize=10)
ax.set_title('(a) Feature Importance', fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# Panel (b): Group importance
ax = axes[1]
bars = ax.barh(range(len(g_names)), g_vals, color=colors, edgecolor='#333', linewidth=0.6, height=0.5)
ax.set_yticks(range(len(g_names)))
ax.set_yticklabels(g_names, fontsize=10)
ax.set_xlabel('Sum of mean |SHAP value|', fontsize=10)
ax.set_title('(b) Feature Group Importance', fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# Panel (c): Temporal importance
ax = axes[2]
ax.plot(time_steps, egfr_shap, 'o-', color='#2ECC71', linewidth=2, markersize=7, label='eGFR value')
ax.plot(time_steps, interval_shap, 's-', color='#45B7D1', linewidth=2, markersize=7, label='Time interval')
ax.plot(time_steps, cumtime_shap, '^-', color='#FF6B6B', linewidth=2, markersize=7, label='Cumulative time')
ax.set_xlabel('Time Step (1=oldest, 5=most recent)', fontsize=10)
ax.set_ylabel('Mean |SHAP value|', fontsize=10)
ax.set_title('(c) Temporal Importance', fontsize=11, fontweight='bold')
ax.set_xticks(time_steps)
ax.legend(fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_combined.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_combined.pdf'), bbox_inches='tight')
plt.close()
print('  shap_combined.png saved.')

# ── Print summary ──
print('\n' + '=' * 60)
print('SHAP Analysis Complete')
print('=' * 60)
print(f'\nTop-5 important features:')
for rank, idx in enumerate(sorted_idx[:5], 1):
    print(f'  {rank}. {FEATURE_NAMES[idx]:20s}  mean|SHAP| = {mean_abs_shap[idx]:.4f}')

print(f'\nGroup importance:')
for name, val in sorted_groups:
    print(f'  {name:20s}  sum mean|SHAP| = {val:.4f}')

print(f'\nAll figures saved to: {OUTPUT_DIR}')
