"""分析20次统计检验的逐次运行数据"""
import csv
import sys
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

rows = []
with open(r'd:\pycharm\py_projects\A_shenyizhi\results\ntd_vs_td_per_run.csv', 'r') as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)

n = len(rows)
td_r2 = np.array([float(r['td_r2']) for r in rows])
ntd_r2 = np.array([float(r['ntd_r2']) for r in rows])
td_rmse = np.array([float(r['td_rmse']) for r in rows])
ntd_rmse = np.array([float(r['ntd_rmse']) for r in rows])
td_mae = np.array([float(r['td_mae']) for r in rows])
ntd_mae = np.array([float(r['ntd_mae']) for r in rows])

print(f'=== {n} runs per-run detail ===')
print(f'{"Run":>3} | {"Seed":>4} | {"TD_R2":>7} | {"NTD_R2":>7} | {"Delta_R2":>10} | Winner')
print('-' * 60)
for r in rows:
    w = 'NTD' if int(r['ntd_wins_r2']) else 'TD '
    run = int(r['run'])
    seed = int(r['seed'])
    td = float(r['td_r2'])
    ntd = float(r['ntd_r2'])
    delta = float(r['delta_r2'])
    print(f'{run:3d} | {seed:4d} | {td:.4f} | {ntd:.4f} | {delta:+.6f} | {w}')

print()
print('=== Summary Statistics ===')
for name, td, ntd in [('R2', td_r2, ntd_r2), ('RMSE', td_rmse, ntd_rmse), ('MAE', td_mae, ntd_mae)]:
    diff = ntd - td
    t_stat, t_p = stats.ttest_rel(ntd, td)
    w_stat, w_p = stats.wilcoxon(ntd, td)
    d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else 0
    if name == 'R2':
        wins = int(np.sum(ntd > td))
    else:
        wins = int(np.sum(ntd < td))
    print(f'\n{name}:')
    print(f'  TD-LSTM:  {np.mean(td):.4f} +/- {np.std(td):.4f}')
    print(f'  NTD-LSTM: {np.mean(ntd):.4f} +/- {np.std(ntd):.4f}')
    print(f'  t-test: t={t_stat:.3f}, p={t_p:.4f}')
    print(f'  Wilcoxon: W={w_stat:.1f}, p={w_p:.4f}')
    print(f'  Cohen d: {d:.3f}')
    print(f'  NTD win rate: {wins}/{n} ({wins/n*100:.0f}%)')

print()
print('=== First 10 vs Last 10 ===')
for label, sl in [('First 10 (seed 42-105)', slice(0, 10)), ('Last 10 (seed 112-175)', slice(10, 20))]:
    t = td_r2[sl]
    nt = ntd_r2[sl]
    w = int(np.sum(nt > t))
    t_s, t_p = stats.ttest_rel(nt, t)
    print(f'{label}: TD={np.mean(t):.4f} NTD={np.mean(nt):.4f} delta={np.mean(nt-t):.6f} wins={w}/10 t_p={t_p:.4f}')
