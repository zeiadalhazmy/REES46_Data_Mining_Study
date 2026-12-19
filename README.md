# REES46 Multi-Granularity E-Commerce Behavioral Data Mining Study

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Out--of--Core%20ETL-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/REES46-109.95M%20Events%20%7C%2014.68%20GB-2E86AB)](#repository-structure)
[![Runtime](https://img.shields.io/badge/Full%20Notebook-68s%20Execution-28A745)](#quick-reproduction)

A complete, leakage-free empirical data mining study across **100% of the October–November 2019 REES46 multi-category e-commerce clickstream dataset** (**109,950,743 events**, **23.02M sessions**, **\$505.15M GMV**)—covering all seven analytical pillars strictly with the best-fit, non-redundant algorithms for this dataset.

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

## Empirical Highlights (Best-Fit Method Per Pillar)

| Pillar | Best-Fit Methods | Key Verified Result |
| :--- | :--- | :--- |
| **Exploration & Quality** | DuckDB full audit, `'unknown'` encoding, `log1p`, Aggregation, `qcut`, **PCA** | Preserves **\$52.81M (10.45% GMV)** in uncategorized orders; smartphones = **66.3% GMV**; 4 PCs = **87.5%** buyer variance. |
| **Spend Forecasting (Regression)** | VIF + **OLS, RidgeCV, LassoCV** (91,286 repeat buyers, Oct→Nov) | Full-cohort **$R^2 = 0.2730$** (`RMSE = 1.2389`); under **VIF = 288.57** ($n=400$), `RidgeCV` shrinks weights **-82.2%** and `LassoCV` prunes **11/16** predictors. |
| **Session Conversion (Classification)** | **Logistic Regression, Decision Tree, Random Forest** (Oct → Nov) | **Random Forest** achieves **ROC-AUC = 0.9032**, **PR-AUC = 0.5037** (`9.0×` baseline), **F1 = 0.5491**; browse-only achieves **0.7775 ROC-AUC**. |
| **Market Basket (Association)** | **FP-Growth** (`Lift >= 1.20`, 29.4k multi-cat sessions) | `cpu → motherboard` (**Lift = 84.93**, Conf `65.3%`), `subwoofer → car player` (**Lift = 19.16**), kitchen triad `hood/hob/oven` (**Lift = 17.35–18.58**). |
| **Customer Segmentation (Clustering)** | **K-Means** (697k buyers) + **DBSCAN** | **18.20% VIP buyers generate 56.38% of GMV (\$284.79M)**; DBSCAN isolates **4.00%** reseller accounts spending **9.0×** normal (**\$4,947.53 vs. \$547.52**). |
| **Anomaly Detection** | **Mahalanobis $D^2$** ($\chi^2$) + **$k$-NN ($k=4$)** (61 daily KPIs) | **Spearman $\rho = 0.762$**; jointly detects **Nov 17 mega-sale (\$57.77M/day)** and **Nov 15 zero-purchase outage (`0` buys despite 5.74M views)**. |

---

## Visual Highlights

### Out-of-Time Session Conversion Benchmark (Oct Train → Nov Test)
![Classification Curves](outputs/figures/fig05_classification_curves.png)

### Customer Segmentation (K-Means Personas + DBSCAN Outliers)
![Customer Clustering](outputs/figures/fig08_customer_clustering.png)

### Daily Multivariate Anomaly Detection (Nov 15 Outage & Nov 17 Mega-Sale)
![Daily Anomalies](outputs/figures/fig09_daily_anomalies.png)

---

## Repository Structure

```text
REES46_Data_Mining_Study/
├── REES46_Data_Mining_Complete_Study.ipynb   # Complete Executable Research Paper (59 cells: 25 MD + 34 short Code cells, 74s)
├── paper/
│   ├── REES46_Research_Paper.md              # Standalone Academic Paper (English)
│   └── Complete_Beginner_Guide_AR.md         # Step-by-Step Arabic Guide & Defense Q&A
├── outputs/
│   ├── figures/                              # 9 crisp 300-DPI PNG charts (fig01–fig09)
│   └── tables/                               # 12 verified CSV result tables (table01–table12)
├── data_raw/
│   └── PUT_2019-Oct.csv_HERE.txt             # Raw CSV placement guide (raw 14.68 GB excluded from Git)
├── requirements.txt
└── .gitignore
```

## Quick Reproduction

```powershell
# 1. Place untouched 2019-Oct.csv and 2019-Nov.csv inside data_raw/
# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Open and run REES46_Data_Mining_Complete_Study.ipynb
```

## References
1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store).
3. Han, J., Pei, J., & Yin, Y. (2000). Mining Frequent Patterns without Candidate Generation. *ACM SIGMOD*.
4. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). DBSCAN. *KDD-96*.
5. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
