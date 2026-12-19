# E-Commerce Session Purchase Prediction Using REES46

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Out--of--Core%20ETL-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Classification-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/REES46-109.95M%20Events%20%7C%2014.68%20GB-2E86AB)](#dataset--pipeline)
[![Runtime](https://img.shields.io/badge/Full%20Notebook-22s%20Execution-28A745)](#repository-structure)

A focused, leakage-free **Binary Classification** study predicting real-time e-commerce session purchase conversion across **100% of the October–November 2019 REES46 clickstream dataset** (**109,950,743 events**, **23.02M sessions**, **\$505.15M GMV**).

---

## Research Team

| # | Author |
| :-: | :--- |
| 1 | **Zeiad Ali Aiedh Merei** |
| 2 | **Ayman Redwan Almtrei** |
| 3 | **Mohammed Rashad Abas** |
| 4 | **Azan Sami Haider** |
| 5 | **Mohammed Abdulnoor Almekhlafi** |
| 6 | **Mohammed Hamod Zabara** |
| 7 | **Akram Alnowirah** |

---

## Out-of-Time Classification Results (80k Oct Train → 100k Nov Test)

| Model | Oct-Val ROC-AUC | **Nov-Test ROC-AUC** | Oct-Val PR-AUC | **Nov-Test PR-AUC** | **Nov-Test F1** | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (150 Trees, d=14)** | **0.7887** | **0.9032** | **0.4165** | **0.5037** | **0.5491** | **0.4434** | 0.7210 |
| **Decision Tree (Entropy, d=6)** | 0.7755 | 0.8948 | 0.3853 | 0.4725 | 0.5275 | 0.3909 | **0.8110** |
| **Logistic Regression (C=10.0)** | 0.7777 | 0.8887 | 0.3705 | 0.4325 | 0.5218 | 0.3865 | 0.8028 |

- **Zero Leakage:** All 17 features are computed strictly prior to `first_purchase_ts`, with scaling and F1 thresholds fitted on October only.
- **Data Quality Integrity:** Encoding missing `category_code` (`32.21%`) as `'unknown'` preserves **\$52.81M (10.45% of store GMV)** that naive `dropna()` would destroy.
- **Early-Stage Signal:** Browse-only features (no cart events) still achieve **0.7775 Nov ROC-AUC** (`0.3330` PR-AUC, 6.0× random baseline), while cart signals lift Nov PR-AUC by **+51.5%**.

---

## Visual Highlights

### Out-of-Time ROC, Precision-Recall & Confusion Matrix
![ROC, PR Curves and Confusion Matrix](outputs/figures/fig04_roc_pr_and_confusion_matrix.png)

### Top Conversion Drivers & Browse-Only vs. Cart Ablation
![Feature Importance and Ablation](outputs/figures/fig05_feature_importance_and_ablation.png)

---

## Repository Structure

```text
REES46_Data_Mining_Study/
├── REES46_Data_Mining_Complete_Study.ipynb   # Concise Executable Research Paper (27 cells, 13/13 executed in 22s)
├── paper/
│   ├── REES46_Research_Paper.md              # Standalone Academic Paper (English)
│   └── Complete_Beginner_Guide_AR.md         # Step-by-Step Arabic Guide & Defense Q&A
├── outputs/
│   ├── figures/                              # 5 crisp 300-DPI PNG charts (fig01–fig05)
│   └── tables/                               # 7 verified CSV result tables (table01–table07)
├── data_raw/
│   └── PUT_2019-Oct.csv_HERE.txt             # Raw CSV placement guide (raw 14.68 GB excluded from Git)
├── requirements.txt
└── .gitignore
```

## Quick Reproduction

```powershell
# 1. Place untouched 2019-Oct.csv and 2019-Nov.csv inside data_raw/
# 2. Create and activate environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Open and run REES46_Data_Mining_Complete_Study.ipynb
```

## References
1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store).
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
