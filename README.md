# NTD-LSTM

Source code for the paper: **A nonlinear time-decay LSTM model for eGFR trajectory prediction after kidney transplantation: a retrospective dual-cohort study**

NTD-LSTM augments the standard LSTM with a logarithmic time-decay gate for predicting post-kidney transplant eGFR trajectories from irregularly sampled clinical data.

## Repository Structure

```
├── models/
│   └── NTD_LSTM.py           # Proposed NTD-LSTM model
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

- **KT-924** (Private): Not publicly available due to patient privacy. Access requests may be submitted by emailing the corresponding author (Yong Dai: daiyong22@aust.edu.cn).
- **MIMIC-KT** (Public): Derived from [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/) under a credentialed data use agreement. The extraction script is provided in `data_processing/process_mimic_kt.py`.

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
