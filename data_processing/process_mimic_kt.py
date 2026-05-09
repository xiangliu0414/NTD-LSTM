"""
MIMIC-IV 肾移植患者 eGFR时间序列数据处理

从MIMIC-IV中筛选肾移植相关患者(ICD: Z94.0, V42.0等)，
提取其肌酐记录，计算eGFR，生成与私有数据集兼容的格式。
"""

import os
import sys
import numpy as np
import pandas as pd

# ============================================================
# 配置
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = SCRIPT_DIR

# 自动检测MIMIC-IV路径
RAW_DIR = None
for _drive in ['F:\\', 'D:\\', 'C:\\']:
    if not os.path.exists(_drive):
        continue
    for _d in os.listdir(_drive):
        if 'mimic' in _d.lower() and os.path.isdir(os.path.join(_drive, _d)):
            _candidate = os.path.join(_drive, _d)
            for _sub in os.listdir(_candidate):
                if 'mimic' in _sub.lower() and os.path.isdir(os.path.join(_candidate, _sub)):
                    _inner = os.path.join(_candidate, _sub)
                    if os.path.exists(os.path.join(_inner, 'hosp')):
                        RAW_DIR = _inner
                        break
            if RAW_DIR is None and os.path.exists(os.path.join(_candidate, 'hosp')):
                RAW_DIR = _candidate
            if RAW_DIR:
                break
    if RAW_DIR:
        break

if RAW_DIR is None:
    RAW_DIR = os.path.join(SCRIPT_DIR, 'raw')

# 肾移植诊断ICD码
KT_ICD9 = ['V420']  # 肾移植状态
KT_ICD10 = ['Z940', 'T8610', 'T8611', 'T8612', 'T8613', 'T8619']  # 肾移植状态+并发症

# 肾移植手术ICD码 (用于精确定位手术日期)
KT_PROC_ICD9 = ['5569']  # 肾移植手术
KT_PROC_ICD10 = ['0TY00Z0', '0TY10Z0', '0TY00Z1', '0TY10Z1']  # 肾移植手术

# 肌酐itemid
CREATININE_ITEMIDS = [50912, 52546]

# CKD-EPI 2021公式参数
CKD_EPI_PARAMS = {
    'F': {'A': 0.7, 'alpha': -0.241, 'beta': -1.200, 'kappa': 142},
    'M': {'A': 0.9, 'alpha': -0.302, 'beta': -1.200, 'kappa': 142},
}

MIN_MEASUREMENTS = 6


# ============================================================
# 函数
# ============================================================

def calculate_egfr_ckd_epi_2021(creatinine, age, gender):
    """CKD-EPI 2021公式"""
    if pd.isna(creatinine) or pd.isna(age) or pd.isna(gender):
        return np.nan
    if creatinine <= 0 or age <= 0:
        return np.nan

    sex = 'F' if gender == 'F' else 'M'
    params = CKD_EPI_PARAMS[sex]
    A = params['A']
    alpha = params['alpha']
    beta = params['beta']
    kappa = params['kappa']

    scr_over_A = creatinine / A
    term1 = min(scr_over_A, 1.0) ** alpha
    term2 = max(scr_over_A, 1.0) ** beta
    age_term = 0.9938 ** age
    sex_factor = 1.012 if sex == 'F' else 1.0

    egfr = kappa * term1 * term2 * age_term * sex_factor
    return min(max(egfr, 1.0), 200.0)


def get_surgery_dates(raw_dir):
    """从procedures_icd中获取肾移植手术日期"""
    proc_file = os.path.join(raw_dir, 'hosp', 'procedures_icd.csv.gz')
    if not os.path.exists(proc_file):
        proc_file = os.path.join(raw_dir, 'hosp', 'procedures_icd.csv')

    print(f'  读取手术记录: {proc_file}')
    proc = pd.read_csv(proc_file)

    mask9 = (proc['icd_version'] == 9) & (proc['icd_code'].isin(KT_PROC_ICD9))
    mask10 = (proc['icd_version'] == 10) & (proc['icd_code'].isin(KT_PROC_ICD10))
    kt_proc = proc[mask9 | mask10]

    # 取每个患者最早的手术日期
    surgery = kt_proc.groupby('subject_id')['chartdate'].min().reset_index()
    surgery.columns = ['subject_id', 'surgery_date']
    surgery['surgery_date'] = pd.to_datetime(surgery['surgery_date'])

    n9 = proc[mask9]['subject_id'].nunique()
    n10 = proc[mask10]['subject_id'].nunique()
    print(f'  ICD-9手术 (55.69): {n9} 患者')
    print(f'  ICD-10手术 (0TY0/0TY1): {n10} 患者')
    print(f'  有手术日期的肾移植患者: {len(surgery)}')

    return surgery


def load_patients(raw_dir):
    """加载患者信息"""
    patients_file = os.path.join(raw_dir, 'hosp', 'patients.csv.gz')
    if not os.path.exists(patients_file):
        patients_file = os.path.join(raw_dir, 'hosp', 'patients.csv')
    return pd.read_csv(patients_file)


def load_creatinine_for_patients(raw_dir, target_ids):
    """加载指定患者的肌酐记录"""
    labevents_file = os.path.join(raw_dir, 'hosp', 'labevents.csv.gz')
    if not os.path.exists(labevents_file):
        labevents_file = os.path.join(raw_dir, 'hosp', 'labevents.csv')

    print(f'  读取文件: {labevents_file}')
    target_set = set(target_ids)
    records = []
    chunk_size = 500000
    total_rows = 0

    for chunk in pd.read_csv(labevents_file, chunksize=chunk_size,
                              usecols=['subject_id', 'itemid', 'charttime', 'valuenum'],
                              dtype={'subject_id': int, 'itemid': int, 'valuenum': float}):
        total_rows += len(chunk)
        # 筛选肾移植患者的肌酐记录
        mask = (chunk['itemid'].isin(CREATININE_ITEMIDS)) & \
               (chunk['subject_id'].isin(target_set)) & \
               (chunk['valuenum'].notna()) & \
               (chunk['valuenum'] > 0) & \
               (chunk['valuenum'] < 30)
        if mask.any():
            records.append(chunk[mask])

        if total_rows % 50000000 == 0:
            n = sum(len(r) for r in records)
            print(f'  已处理 {total_rows:,} 行, 肾移植肌酐记录: {n:,}')

    if records:
        creatinine_df = pd.concat(records, ignore_index=True)
    else:
        creatinine_df = pd.DataFrame()

    print(f'  总行数: {total_rows:,}')
    print(f'  肾移植患者肌酐记录: {len(creatinine_df):,}')
    return creatinine_df


def build_egfr_series(creatinine_df, patients_df, surgery_df):
    """构建术后eGFR时间序列"""
    df = creatinine_df.merge(
        patients_df[['subject_id', 'gender', 'anchor_age', 'anchor_year']],
        on='subject_id', how='left'
    )
    df = df.dropna(subset=['valuenum', 'gender', 'anchor_age'])
    print(f'  有效记录数: {len(df):,}')

    df['charttime'] = pd.to_datetime(df['charttime'])
    df['chart_year'] = df['charttime'].dt.year
    df['age_at_test'] = df['anchor_age'] + (df['chart_year'] - df['anchor_year'])
    df['age_at_test'] = df['age_at_test'].clip(lower=18, upper=100)

    df['eGFR'] = df.apply(
        lambda r: calculate_egfr_ckd_epi_2021(r['valuenum'], r['age_at_test'], r['gender']),
        axis=1
    )
    df = df.dropna(subset=['eGFR'])
    df = df[(df['eGFR'] >= 1) & (df['eGFR'] <= 200)]
    print(f'  有效eGFR记录: {len(df):,}')

    # 合并手术日期，筛选术后数据
    df = df.merge(surgery_df, on='subject_id', how='inner')
    df['days_post_surgery'] = (df['charttime'] - df['surgery_date']).dt.total_seconds() / 86400
    pre_count = len(df)
    df = df[df['days_post_surgery'] >= 0]
    print(f'  术前记录(已排除): {pre_count - len(df):,}')
    print(f'  术后eGFR记录: {len(df):,}')
    print(f'  涉及患者: {df["subject_id"].nunique()}')
    print(f'  eGFR范围: {df["eGFR"].min():.1f} ~ {df["eGFR"].max():.1f}')
    print(f'  eGFR均值: {df["eGFR"].mean():.1f} ± {df["eGFR"].std():.1f}')
    print(f'  术后天数: {df["days_post_surgery"].min():.1f} ~ {df["days_post_surgery"].max():.1f}')

    # 按患者+日期去重
    df['date'] = df['charttime'].dt.date
    df = df.sort_values(['subject_id', 'charttime'])
    df = df.drop_duplicates(subset=['subject_id', 'date'], keep='first')
    print(f'  去重后记录: {len(df):,}')

    return df


def split_data(df, min_measurements=MIN_MEASUREMENTS):
    """筛选并划分数据集"""
    counts = df.groupby('subject_id').size()
    qualified = counts[counts >= min_measurements].index
    df = df[df['subject_id'].isin(qualified)]
    print(f'  合格患者 (≥{min_measurements}次): {len(qualified)}')

    per_patient = df.groupby('subject_id').size()
    print(f'  检测次数: 中位{per_patient.median():.0f}, 均值{per_patient.mean():.1f}, 最大{per_patient.max()}')

    # 7:1.5:1.5划分
    ids = np.array(sorted(qualified))
    np.random.seed(42)
    np.random.shuffle(ids)
    n = len(ids)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train:n_train + n_val])
    test_ids = set(ids[n_train + n_val:])

    train_df = df[df['subject_id'].isin(train_ids)]
    val_df = df[df['subject_id'].isin(val_ids)]
    test_df = df[df['subject_id'].isin(test_ids)]

    print(f'\n  训练集: {len(train_df):,} 条 ({len(train_ids)} 患者)')
    print(f'  验证集: {len(val_df):,} 条 ({len(val_ids)} 患者)')
    print(f'  测试集: {len(test_df):,} 条 ({len(test_ids)} 患者)')

    return train_df, val_df, test_df


def save_data(train_df, val_df, test_df):
    """保存为与私有数据集兼容的格式 (含days_post_surgery)"""
    print('\n保存数据...')

    def format_df(df):
        df = df.copy()
        df['date_dt'] = pd.to_datetime(df['charttime'])

        result = pd.DataFrame({
            'patient_id': df['subject_id'].values,
            'date': df['date_dt'].dt.strftime('%Y-%m-%d').values,
            'days_since_first': df['days_post_surgery'].round(2).values,
            'eGFR': df['eGFR'].round(2).values
        })
        return result

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_out = format_df(train_df)
    val_out = format_df(val_df)
    test_out = format_df(test_df)

    train_out.to_csv(os.path.join(OUTPUT_DIR, 'train.csv'), index=False)
    val_out.to_csv(os.path.join(OUTPUT_DIR, 'val.csv'), index=False)
    test_out.to_csv(os.path.join(OUTPUT_DIR, 'test.csv'), index=False)

    print(f'  train.csv: {len(train_out):,} 条')
    print(f'  val.csv:   {len(val_out):,} 条')
    print(f'  test.csv:  {len(test_out):,} 条')
    print(f'  保存位置: {OUTPUT_DIR}')


# ============================================================
# 主流程
# ============================================================

def main():
    print('=' * 70)
    print('MIMIC-IV 肾移植术后 eGFR时间序列数据处理')
    print('=' * 70)

    print(f'\n检测到数据目录: {RAW_DIR}')

    if not os.path.exists(RAW_DIR):
        print(f'\n[错误] 数据目录不存在: {RAW_DIR}')
        return

    # Step 1: 获取肾移植手术日期
    print('\n[1/5] 获取肾移植手术记录...')
    surgery_df = get_surgery_dates(RAW_DIR)

    if len(surgery_df) == 0:
        print('[错误] 未找到肾移植手术记录')
        return

    kt_ids = surgery_df['subject_id'].values

    # Step 2: 加载患者信息
    print('\n[2/5] 加载患者信息...')
    patients_df = load_patients(RAW_DIR)
    kt_patients = patients_df[patients_df['subject_id'].isin(kt_ids)]
    print(f'  肾移植患者信息: {len(kt_patients)}')

    # Step 3: 加载肌酐记录
    print('\n[3/5] 加载肾移植患者肌酐记录 (需要几分钟)...')
    creatinine_df = load_creatinine_for_patients(RAW_DIR, kt_ids)

    if len(creatinine_df) == 0:
        print('[错误] 未找到肌酐记录')
        return

    # Step 4: 构建术后eGFR序列
    print('\n[4/5] 构建术后eGFR时间序列...')
    egfr_df = build_egfr_series(creatinine_df, patients_df, surgery_df)

    # Step 5: 划分数据集
    print('\n[5/5] 筛选与划分数据集...')
    train_df, val_df, test_df = split_data(egfr_df)

    # 保存
    save_data(train_df, val_df, test_df)

    # 统计
    print('\n' + '=' * 70)
    print('处理完成!')
    print('=' * 70)

    for name, df_out in [('train', train_df), ('val', val_df), ('test', test_df)]:
        egfr = df_out['eGFR']
        days = df_out['days_post_surgery']
        print(f'  {name}: eGFR = {egfr.mean():.1f}±{egfr.std():.1f} '
              f'(范围: {egfr.min():.1f}~{egfr.max():.1f}), '
              f'术后天数: {days.min():.0f}~{days.max():.0f}')


if __name__ == '__main__':
    main()
