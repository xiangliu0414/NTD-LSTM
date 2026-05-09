"""
MIMIC-IV 多模型对比实验统一脚本

在MIMIC-IV eGFR数据上运行所有对比模型:
  TD-LSTM, NTD-LSTM, T-LSTM, ATTAIN, SeFT, mTAN, GRU-D

用法:
  python run_mimic_experiments.py                    # 运行所有模型
  python run_mimic_experiments.py --models NTD_LSTM TD_LSTM  # 指定模型
  python run_mimic_experiments.py --max_patients 2000        # 限制患者数
"""

import os
import sys
import argparse
import random
import time
import json
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 添加路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'models'))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'mymodel'))

from data_utils import (
    get_project_paths, load_mimic_data,
    build_samples_with_intervals, build_samples_with_mask
)


# ============================================================
# 数据集类
# ============================================================

class eGFRDataset(Dataset):
    """通用eGFR数据集 (带时间间隔)"""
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
        }
        if 'hist_mask' in s:
            item['hist_mask'] = torch.tensor(s['hist_mask'], dtype=torch.float32)
        return item


# ============================================================
# 模型注册
# ============================================================

def get_model(model_name, hidden_size=48, device='cpu'):
    """根据名称创建模型"""
    if model_name == 'TD_LSTM':
        from TD_LSTM import TDLSTMPredictor
        model = TDLSTMPredictor(input_size=2, hidden_size=hidden_size)
    elif model_name == 'NTD_LSTM':
        from NTD_LSTM import NTDLSTMPredictor
        model = NTDLSTMPredictor(input_size=2, hidden_size=hidden_size)
    elif model_name == 'T_LSTM':
        from T_LSTM import TLSTMPredictor
        model = TLSTMPredictor(input_size=2, hidden_size=hidden_size)
    elif model_name == 'ATTAIN':
        from ATTAIN import ATTAINPredictor
        model = ATTAINPredictor(input_size=2, hidden_size=hidden_size)
    elif model_name == 'SeFT':
        from SeFT import SeFTPredictor
        model = SeFTPredictor(hidden_dim=hidden_size, num_heads=4)
    elif model_name == 'mTAN':
        from mTAN import mTANPredictor
        model = mTANPredictor(input_dim=1, hidden_dim=hidden_size, num_heads=4, num_layers=2)
    elif model_name == 'GRU_D':
        from GRU_D import GRUDPredictor
        model = GRUDPredictor(input_size=2, hidden_size=hidden_size)
    else:
        raise ValueError(f'未知模型: {model_name}')

    return model.to(device)


def needs_mask(model_name):
    return model_name == 'GRU_D'


# ============================================================
# 训练与评估
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device, use_mask=False):
    model.train()
    total_loss = 0
    for batch in loader:
        ht = batch['hist_time'].to(device)
        hi = batch['hist_intervals'].to(device)
        hv = batch['hist_value'].to(device)
        qt = batch['query_time'].to(device)
        tgt = batch['target_value'].to(device)

        optimizer.zero_grad()
        if use_mask:
            hm = batch['hist_mask'].to(device)
            pred = model(ht, hi, hv, hm, qt)
        else:
            pred = model(ht, hi, hv, qt)
        loss = criterion(pred, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(tgt)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device, use_mask=False):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            ht = batch['hist_time'].to(device)
            hi = batch['hist_intervals'].to(device)
            hv = batch['hist_value'].to(device)
            qt = batch['query_time'].to(device)
            tgt = batch['target_value'].to(device)

            if use_mask:
                hm = batch['hist_mask'].to(device)
                pred = model(ht, hi, hv, hm, qt)
            else:
                pred = model(ht, hi, hv, qt)
            loss = criterion(pred, tgt)
            total_loss += loss.item() * len(tgt)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(tgt.cpu().numpy().flatten())

    n = len(loader.dataset)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    return total_loss / n, rmse, mae, r2


def run_single_model(model_name, train_loader, val_loader, test_loader,
                     hidden_size, lr, epochs, patience, device, results_dir):
    """训练并评估单个模型"""
    print(f'\n{"=" * 60}')
    print(f'  模型: {model_name}')
    print(f'{"=" * 60}')

    model = get_model(model_name, hidden_size=hidden_size, device=device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  参数量: {param_count:,}')

    use_mask = needs_mask(model_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    best_epoch = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, use_mask)
        val_loss, val_rmse, val_mae, val_r2 = evaluate(model, val_loader, criterion, device, use_mask)
        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs} | '
                  f'Train: {train_loss:.4f} | Val RMSE: {val_rmse:.4f} | R2: {val_r2:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'  早停于 Epoch {epoch}')
                break

    train_time = time.time() - t0

    if best_state:
        model.load_state_dict(best_state)

    _, test_rmse, test_mae, test_r2 = evaluate(model, test_loader, criterion, device, use_mask)

    print(f'\n  测试结果:')
    print(f'    RMSE: {test_rmse:.4f}')
    print(f'    MAE:  {test_mae:.4f}')
    print(f'    R2:   {test_r2:.4f}')
    print(f'    最佳Epoch: {best_epoch}')
    print(f'    训练时间: {train_time:.1f}s')

    # 保存模型
    save_path = os.path.join(results_dir, f'mimic_best_{model_name}.pth')
    torch.save(best_state, save_path)

    return {
        'model': model_name,
        'rmse': round(test_rmse, 4),
        'mae': round(test_mae, 4),
        'r2': round(test_r2, 4),
        'params': param_count,
        'best_epoch': best_epoch,
        'train_time': round(train_time, 1),
    }


# ============================================================
# 主函数
# ============================================================

ALL_MODELS = ['TD_LSTM', 'NTD_LSTM', 'T_LSTM', 'ATTAIN', 'SeFT', 'mTAN', 'GRU_D']


def main():
    parser = argparse.ArgumentParser(description='MIMIC-IV 多模型对比实验')
    parser.add_argument('--models', nargs='+', default=ALL_MODELS,
                        help='要运行的模型列表')
    parser.add_argument('--dataset', type=str, default='mimic',
                        choices=['mimic', 'mimic_kt'],
                        help='数据集: mimic(全体) 或 mimic_kt(肾移植术后)')
    parser.add_argument('--max_patients', type=int, default=5000,
                        help='每个split最大患者数 (默认5000, 0=不限制)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_size', type=int, default=48)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_name = 'MIMIC-IV 肾移植术后' if args.dataset == 'mimic_kt' else 'MIMIC-IV 全体'
    print('=' * 60)
    print(f'{dataset_name} eGFR 多模型对比实验')
    print('=' * 60)
    print(f'设备: {device}')
    print(f'数据集: {args.dataset}')
    print(f'模型: {args.models}')
    print(f'超参数: hidden={args.hidden_size}, lr={args.lr}, batch={args.batch_size}')
    max_p = args.max_patients if args.max_patients > 0 else None
    print(f'最大患者数/split: {max_p or "不限制"}')

    # 加载数据
    _, data_dir, results_dir = get_project_paths(dataset=args.dataset)
    print(f'\n加载数据: {data_dir}')
    train_df, val_df, test_df = load_mimic_data(
        data_dir, max_patients=max_p, seed=args.seed
    )
    print(f'训练集: {len(train_df):,} 条, {train_df["ID"].nunique()} 患者')
    print(f'验证集: {len(val_df):,} 条, {val_df["ID"].nunique()} 患者')
    print(f'测试集: {len(test_df):,} 条, {test_df["ID"].nunique()} 患者')

    # 构建样本 (带间隔)
    print('\n构建样本 (输入5 → 预测1)...')
    train_samples_iv = build_samples_with_intervals(train_df, input_len=5, pred_len=1)
    val_samples_iv = build_samples_with_intervals(val_df, input_len=5, pred_len=1)
    test_samples_iv = build_samples_with_intervals(test_df, input_len=5, pred_len=1)
    print(f'训练: {len(train_samples_iv):,}, 验证: {len(val_samples_iv):,}, 测试: {len(test_samples_iv):,}')

    # 带mask的样本 (GRU-D)
    train_samples_mk, val_samples_mk, test_samples_mk = None, None, None
    if 'GRU_D' in args.models:
        print('构建带mask样本 (GRU-D)...')
        train_samples_mk = build_samples_with_mask(train_df, input_len=5, pred_len=1)
        val_samples_mk = build_samples_with_mask(val_df, input_len=5, pred_len=1)
        test_samples_mk = build_samples_with_mask(test_df, input_len=5, pred_len=1)

    # 运行所有模型
    all_results = []
    for model_name in args.models:
        # 选择合适的样本
        if needs_mask(model_name):
            tr_s, va_s, te_s = train_samples_mk, val_samples_mk, test_samples_mk
        else:
            tr_s, va_s, te_s = train_samples_iv, val_samples_iv, test_samples_iv

        train_loader = DataLoader(eGFRDataset(tr_s), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(eGFRDataset(va_s), batch_size=args.batch_size)
        test_loader = DataLoader(eGFRDataset(te_s), batch_size=args.batch_size)

        try:
            result = run_single_model(
                model_name, train_loader, val_loader, test_loader,
                args.hidden_size, args.lr, args.epochs, args.patience,
                device, results_dir
            )
            all_results.append(result)
        except Exception as e:
            print(f'\n  [错误] {model_name} 失败: {e}')
            import traceback
            traceback.print_exc()
            all_results.append({
                'model': model_name, 'rmse': None, 'mae': None,
                'r2': None, 'params': None, 'error': str(e)
            })

    # 汇总结果
    print('\n' + '=' * 60)
    print('MIMIC-IV 实验结果汇总')
    print('=' * 60)
    print(f'{"模型":<12} {"RMSE":>8} {"MAE":>8} {"R²":>8} {"参数量":>10} {"时间(s)":>8}')
    print('-' * 60)

    valid_results = [r for r in all_results if r.get('r2') is not None]
    valid_results.sort(key=lambda x: x['r2'], reverse=True)

    for r in valid_results:
        print(f'{r["model"]:<12} {r["rmse"]:>8.4f} {r["mae"]:>8.4f} '
              f'{r["r2"]:>8.4f} {r["params"]:>10,} {r["train_time"]:>8.1f}')

    # 保存JSON结果 (转换numpy类型为Python原生类型)
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(v) for v in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
        return obj

    result_file = os.path.join(results_dir, f'{args.dataset}_experiment_results.json')
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(convert_to_native({
            'config': {
                'dataset': args.dataset,
                'max_patients': args.max_patients,
                'hidden_size': args.hidden_size,
                'lr': args.lr,
                'batch_size': args.batch_size,
                'seed': args.seed,
                'train_samples': len(train_samples_iv),
                'val_samples': len(val_samples_iv),
                'test_samples': len(test_samples_iv),
            },
            'results': all_results
        }), f, indent=2, ensure_ascii=False)
    print(f'\n结果已保存: {result_file}')


if __name__ == '__main__':
    main()
