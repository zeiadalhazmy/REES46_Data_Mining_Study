# REES46 Multi-Granularity E-Commerce Behavioral Data Mining Study

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Out--of--Core%20ETL-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Benchmark-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/REES46-109.95M%20Events%20%7C%2014.68%20GB-2E86AB)](#dataset--architecture)
[![Status](https://img.shields.io/badge/Reproducibility-100%25%20Executed-28A745)](#repository-structure)

An end-to-end, leakage-free empirical data mining study and executable research paper analyzing **100% of the October–November 2019 REES46 multi-category e-commerce clickstream dataset** (**109,950,743 events**, **23.02 million sessions**, **\$505.15M GMV** across 61 consecutive days).

---

## Research Team

| # | Team Member |
| :-: | :--- |
| 1 | **Zeiad Ali Aiedh Merei** |
| 2 | **Ayman Redwan Almtrei** |
| 3 | **Mohammed Rashad Abass** |
| 4 | **Azan Sami Haider Alaswadi** |
| 5 | **Mohammed Hamoud Zabara** |
| 6 | **Mohammed Abdulfatah Almekhlafi** |
| 7 | **Akram Alnowirah** |

---

## Executive Summary of Empirical Findings

| Analytical Pillar | Unit of Analysis | Key Verified Result |
| :--- | :--- | :--- |
| **Full-Population Audit & Data Quality** | 109,950,743 events (Oct–Nov 2019) | Retaining missing `category_code` (`32.21%`) as `'unknown'` preserves **407,643 valid purchases worth \$52.81M (10.45% of GMV)**; smartphones represent **66.3% (\$334.87M)** of total GMV. |
| **Preprocessing, Sampling & PCA** | Hourly/Daily KPIs & 697,470 buyers | Temporal aggregation cuts revenue CV by **-72.5%** (`1.327 → 0.365`); chronological first-100k slicing underestimates cart rate by **-44.3%**; 4 PCA components capture **87.5%** of buyer variance. |
| **Longitudinal Spend Forecasting (Regression)** | 91,286 Oct→Nov repeat buyers | Zero-leakage spend forecast achieves **$R^2 = 0.2730$** (`RMSE = 1.2389`). Under severe multicollinearity (**VIF up to 288.57**) & small-sample stress ($n=400$), `RidgeCV` cuts $L_1$ weights by **-82.2%** and `LassoCV` eliminates **11/16** redundant features. |
| **Real-Time Conversion Prediction (Classification)** | 200k stratified sessions (Oct → Nov) | Strictly pre-purchase SQL-truncated features achieve **ROC-AUC = 0.9031** & **PR-AUC = 0.5045** (`Random Forest`) and **F1 = 0.5564** (`HistGradientBoosting`) out-of-time; ablation quantifies **+48.5%** PR-AUC gain from improved November cart logging. |
| **Market Basket Cross-Sell (FP-Growth)** | 29.4k multi-cat sessions & 93.9k buyers | Lift-filtered (`Lift >= 1.20`) rules uncover `cpu → motherboard` (**Lift = 84.93**, Conf 65.3%), `subwoofer → car audio player` (**Lift = 19.16**), kitchen triad `hood/hob/oven` (**Lift = 17.35–18.58**), and `refrigerator → washer` (**Lift = 2.00**). |
| **Customer & Category Segmentation (Clustering)** | 697,470 buyers & Top 30 categories | K-Means isolates **18.20% VIP buyers driving 56.38% of GMV (\$284.79M)**; DBSCAN separates **4.00%** extreme reseller accounts spending **9.0×** the core mean (**\$4,947.53 vs. \$547.52**); Group Average linkage leads category hierarchy (**Cophenetic = 0.8062**). |
| **Multivariate Anomaly Detection** | 61 daily KPI deltas & 50k sessions | Parametric Mahalanobis $D^2$ and nonparametric $k$-NN (**Spearman $\rho = 0.762$**) jointly flag the **Nov 17 mega-sale (\$57.77M single-day GMV; 11.4% of 2-month revenue)** and a **Nov 15 purchase-tracking outage (`0` logged buys despite 5.74M views & 483k carts)**. |

---

## Visual Highlights

### Out-of-Time Session Conversion Benchmark (Oct Train → Nov Test)
![Out-of-Time ROC and Precision-Recall Curves](outputs/figures/fig11_classification_roc_pr.png)

### Daily Multivariate Retail Anomaly Detection (Mahalanobis $D^2$ vs. $\chi^2_{0.99}$)
![Daily Multivariate Retail Anomaly Detection](outputs/figures/fig17_daily_anomalies.png)

---

## Repository Structure

```text
REES46_Data_Mining_Study/
├── REES46_Data_Mining_Complete_Study.ipynb   # Unified Executable Research Paper (80 cells, 100% executed)
├── paper/
│   ├── REES46_Research_Paper.md              # Standalone Academic Research Paper (English, IMRaD)
│   ├── Methodology_Guide_AR.md               # Arabic Methodological Rationale & Q&A Reference
│   └── Complete_Beginner_Guide_AR.md         # Comprehensive Arabic Technical Walkthrough
├── outputs/
│   ├── figures/                              # 17 publication-resolution (300 DPI) PNG charts
│   └── tables/                               # 19 verified CSV result tables
├── data_raw/
│   └── PUT_2019-Oct.csv_HERE.txt             # Raw CSV placement guide (raw 14.68 GB files excluded from Git)
├── requirements.txt                          # Exact Python dependencies
└── .gitignore
```

---

## Dataset & Architecture

- **Source:** REES46 Multi-Category E-Commerce Behavior Dataset (`2019-Oct.csv` & `2019-Nov.csv`, [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)).
- **Engineering:** Raw CSV logs (`14.68 GB`) remain untouched in `data_raw/` and are converted out-of-core via **DuckDB** into compressed **Parquet** analytical views (`data_processed/`), enabling fast, deterministic, leakage-free execution in standard Pandas & Scikit-Learn.

### Quick Reproduction

```powershell
# 1. Place untouched 2019-Oct.csv and 2019-Nov.csv inside data_raw/
# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Launch Jupyter / VS Code and run REES46_Data_Mining_Complete_Study.ipynb
```

---

## Primary References

1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 Marketing Platform / Open CDP Project.
3. Han, J., Pei, J., & Yin, Y. (2000). Mining Frequent Patterns without Candidate Generation. *ACM SIGMOD*.
4. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. *KDD-96*.
