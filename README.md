# NTD-LSTM: Nonlinear Time-Decay LSTM for eGFR Trajectory Prediction After Kidney Transplantation

This repository contains the source code and experimental results for the paper:

> **A nonlinear time-decay LSTM model for eGFR trajectory prediction after kidney transplantation: a retrospective dual-cohort study**
>
> Liu Xiang, Yaoshuang Zou, Feng Zhu, Xuejia Zheng, Junhong Liu, Zimeng Liu, Feilong Xu, Baoyao Wang*, Jie Song*, Yong Dai*

## Overview

NTD-LSTM augments the standard LSTM cell with a **time-decay gate** driven by a **logarithmic time transformation**, achieving power-law-modulated temporal memory control with minimal structural modification (96 additional parameters, 0.6% overhead). The model is designed for predicting post-kidney transplant estimated glomerular filtration rate (eGFR) trajectories from irregularly sampled clinical data.

### Key Results

| Dataset | R² | RMSE | MAE |
|---------|-----|------|-----|
| KT-924 (Development) | 0.9296 | 6.689 | 4.703 |
| MIMIC-KT (External Validation) | 0.9006 | 8.380 | 5.506 |

## Repository Structure

```
├── models/                    # Model implementations (13 methods)
│   ├── NTD_LSTM.py           # Proposed model
│   ├── TD_LSTM.py            # Time-Decay LSTM (linear decay)
│   ├── T_LSTM.py             # T-LSTM (Baytas et al., 2017)
│   ├── LSTM.py               # Standard LSTM
│   ├── GRU.py                # Standard GRU
│   ├── GRU_D.py              # GRU-D (Che et al., 2018)
│   ├── Deep_kidney.py        # Deep-kidney (Saif et al., 2024)
│   ├── mTAN.py               # Multi-Time Attention Network
│   ├── SeFT.py               # Set Functions for Time Series
│   ├── ATTAIN.py             # ATTAIN (Zhang et al., 2019)
│   ├── DATA_GRU.py           # DATA-GRU (Tan et al., 2020)
│   ├── TFT.py                # Temporal Fusion Transformer
│   └── Informer.py           # Informer
├── utils/
│   ├── data_utils.py         # Data loading and preprocessing utilities
│   └── baseline_model.py     # Training and evaluation framework
├── experiments/
│   ├── statistical_test_3models.py      # 20-run statistical comparison
│   ├── clinical_experiments.py          # Clinical safety analysis (KDIGO thresholds)
│   ├── interpretability_analysis.py     # Decay function, gate dynamics, sensitivity
│   ├── lstm_cell_variants.py            # Cell architecture ablation (Table 7)
│   ├── ntd_hyperparam_search.py         # Hyperparameter grid search (Table 8)
│   ├── run_mimic_experiments.py         # External validation on MIMIC-KT
│   ├── shap_analysis.py                # SHAP-based feature attribution
│   └── analyze_per_run.py              # Per-run result analysis
├── data_processing/
│   ├── preprocess_data.py    # KT-924 data preprocessing
│   ├── split_dataset.py      # Patient-level train/val/test split
│   └── process_mimic_kt.py   # MIMIC-KT cohort extraction and processing
├── results/                   # Experimental results
│   ├── NTD_LSTM_20runs_per_run.csv
│   ├── NTD_LSTM_20runs_summary.txt
│   ├── TD_LSTM_20runs_per_run.csv
│   ├── TD_LSTM_20runs_summary.txt
│   ├── T_LSTM_20runs_per_run.csv
│   ├── T_LSTM_20runs_summary.txt
│   └── mimic_kt_all_results.json
├── README.md
├── requirements.txt
└── .gitignore
```

## Requirements

- Python 3.11
- PyTorch 2.1+
- NumPy, Pandas, Scikit-learn
- SHAP (for feature attribution)
- SciPy (for statistical tests)
- Matplotlib (for visualization)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Availability

- **KT-924** (Private): Single-center kidney transplant cohort from the 924th Hospital of the PLA Joint Logistics Support Force. Due to patient privacy and institutional data sharing policies, this dataset is not publicly available. Researchers interested in accessing this dataset may submit a request by emailing the corresponding author (Baoyao Wang: 572920410@qq.com), subject to institutional approval and a data use agreement.
- **MIMIC-KT** (Public): Derived from the publicly available MIMIC-IV database (version 3.1), accessible via PhysioNet: [https://physionet.org/content/mimiciv/](https://physionet.org/content/mimiciv/). Access requires completion of a credentialed data use agreement. The cohort extraction and preprocessing script is provided in `data_processing/process_mimic_kt.py`.

## Usage

### 1. Data Preprocessing

```bash
# For KT-924 private dataset
python data_processing/preprocess_data.py
python data_processing/split_dataset.py

# For MIMIC-KT public dataset (requires MIMIC-IV access)
python data_processing/process_mimic_kt.py
```

### 2. Model Training and Evaluation

```bash
# Train and evaluate all 13 models on KT-924
python utils/baseline_model.py

# External validation on MIMIC-KT
python experiments/run_mimic_experiments.py
```

### 3. Statistical Testing (20 Independent Runs)

```bash
python experiments/statistical_test_3models.py
```

### 4. Clinical Safety Analysis

```bash
python experiments/clinical_experiments.py
```

### 5. Interpretability Analysis

```bash
# Decay function, gate dynamics, time interval sensitivity
python experiments/interpretability_analysis.py

# SHAP-based feature attribution
python experiments/shap_analysis.py
```

### 6. Robustness Analysis

```bash
# Cell architecture ablation (Table 7)
python experiments/lstm_cell_variants.py

# Hyperparameter sensitivity (Table 8)
python experiments/ntd_hyperparam_search.py
```

## Core Innovation

The key modification is a single line change in the decay gate computation:

```python
# TD-LSTM (linear decay):
decay = torch.sigmoid(self.W_d(delta_t))

# NTD-LSTM (nonlinear decay, inspired by the Power Law of Forgetting):
decay = torch.sigmoid(self.W_d(torch.log1p(delta_t)))
```

This logarithmic transformation provides:
- **Sublinear sensitivity**: heightened responsiveness to short-interval differences (clinically critical early post-transplant) with diminishing sensitivity for long intervals (stable follow-up)
- **Heterogeneous temporal representations**: 79.2% of hidden dimensions learn memory-preserving behavior while 20.8% exhibit classical power-law forgetting

## Citation

If you use this code in your research, please cite:

```bibtex
@article{xiang2025ntdlstm,
  title={A nonlinear time-decay LSTM model for eGFR trajectory prediction after kidney transplantation: a retrospective dual-cohort study},
  author={Xiang, Liu and Zou, Yaoshuang and Zhu, Feng and Zheng, Xuejia and Liu, Junhong and Liu, Zimeng and Xu, Feilong and Wang, Baoyao and Song, Jie and Dai, Yong},
  journal={PeerJ},
  year={2025}
}
```

## License

This project is licensed under the MIT License.

## Ethics Statement

This study was approved by the Medical Ethics Committee of the 924th Hospital of the PLA Joint Logistics Support Force (Approval No. Gui-Yi [2025] No. 173). The MIMIC-IV dataset was accessed under a PhysioNet credentialed data use agreement.
