# Multi-Granularity Behavioral Data Mining on Large-Scale E-Commerce Clickstreams: An Empirical Study of REES46 (Oct–Nov 2019)

### Research Team

| # | Author |
| :-: | :--- |
| 1 | **Zeiad Ali Aiedh Merei** |
| 2 | **Ayman Redwan Almtrei** |
| 3 | **Mohammed Rashad Abas** |
| 4 | **Azan Sami Haider** |
| 5 | **Mohammed Abdulnoor Almekhlafi** |
| 6 | **Mohammed Hamod Zabara** |
| 7 | **Akram Alnowirah** |

### Study Profile

| Attribute | Specification |
| :--- | :--- |
| **Dataset** | REES46 Multi-Category E-Commerce Behavior Logs (`2019-Oct.csv` & `2019-Nov.csv`) |
| **Scale** | **109,950,743** events \| **14.68 GB** raw CSV \| **23.02M** sessions \| **\$505.15M** GMV (61 days) |
| **Executable Paper** | [REES46_Data_Mining_Complete_Study.ipynb](../REES46_Data_Mining_Complete_Study.ipynb) (59 cells: 25 MD + 34 short Code cells; 100% executed) |
| **Empirical Artifacts** | 9 publication-resolution figures (`outputs/figures/`) and 12 verified tables (`outputs/tables/`) |

---

## Abstract

We conduct a complete, leakage-free data mining study across **100% of the October–November 2019 REES46 multi-category e-commerce clickstream dataset** (**109,950,743 events**, **23.02M sessions**, **\$505.15M GMV**). Rather than applying redundant or ill-fitting algorithms indiscriminately to raw click rows, we engineer aligned out-of-core Parquet views via DuckDB and pair each analytical pillar exclusively with the methods that match its empirical and computational structure.

Our investigation yields six primary findings: **(1)** Retaining missing `category_code` records (`32.21%`) as `'unknown'` preserves **407,643 valid orders worth \$52.81M (10.45% of GMV)**, temporal aggregation reduces revenue CV by **-72.5%**, and 4 PCA components capture **87.5%** of buyer variance. **(2)** Longitudinal spend forecasting across **91,286 Oct→Nov repeat buyers** achieves **$R^2 = 0.2730$** (`RMSE = 1.2389`), while under severe multicollinearity (**VIF up to 288.57**) and small-segment stress ($n=400$), `RidgeCV` cuts $L_1$ weight norms by **-82.2%** and `LassoCV` eliminates **11/16** redundant predictors. **(3)** Strictly pre-purchase session conversion prediction trained on October and tested out-of-time on November reaches **ROC-AUC = 0.9032**, **PR-AUC = 0.5037**, and **F1 = 0.5491** with **Random Forest**, outperforming tuned **Decision Tree** (`0.8948`) and **Logistic Regression** (`0.8887`), while browse-only clicks retain **0.7775 ROC-AUC**. **(4)** Lift-filtered **FP-Growth** (`Lift >= 1.20`) uncovers genuine checkout bundles free of smartphone dominance (`66.3%` GMV), led by `cpu → motherboard` (**Lift = 84.93**, Conf `65.3%`), `subwoofer → car audio player` (**Lift = 19.16**), and kitchen appliances `hood / hob / oven` (**Lift = 17.35–18.58**). **(5)** **K-Means** across all **697,470 buyers** shows **18.20% VIP buyers generate 56.38% of GMV (\$284.79M)**, while **DBSCAN** isolates **4.00%** extreme reseller accounts spending **9.0×** the core mean (**\$4,947.53 vs. \$547.52**). **(6)** Parametric **Mahalanobis $D^2$** and nonparametric **$k$-NN ($k=4$)** (**Spearman $\rho = 0.762$**) jointly detect both the **November 17 mega-sale (\$57.77M single-day GMV)** and a **November 15 purchase-tracking outage (`0` logged buys despite 5.74M views and 483k carts)**.

---

## 1. Method Selection Rationale (Granularity-Task Alignment)

| Pillar | Analytical Unit | Methods Selected (Best Fit) | Deliberately Excluded & Why |
| :--- | :--- | :--- | :--- |
| **Exploration** | 109.95M events + 200k sample + 697k buyers | Population audit, Funnel, Log-price, Pareto GMV, RFM Correlation | Numeric stats on nominal IDs |
| **Preprocessing & PCA** | Events + Hourly/Daily + 697k buyers | `'unknown'` encoding, `price>0`, `log1p` Z-score, Aggregation, Sampling check, `qcut`, **PCA** | `dropna()` (destroys \$52.81M GMV); raw-dollar outlier drop |
| **Regression** | 91,286 Oct→Nov repeat buyers | VIF + **OLS**, **RidgeCV ($L_2$)**, **LassoCV ($L_1$)** | Predicting catalog `price` from raw rows |
| **Classification** | 200k stratified sessions (Oct → Nov) | **Logistic Regression**, **Decision Tree**, **Random Forest** + Ablation | $O(N^2)$ RBF-SVM & redundant classifiers |
| **Association** | 29,414 multi-category sessions | **FP-Growth** (`Lift >= 1.20`) | Apriori (memory blow-up); raw Confidence |
| **Clustering** | 697,470 buyers (RFM-B) | **K-Means** (personas) + **DBSCAN** (outlier/reseller isolation) | Hierarchical & Spectral on 697k buyers ($O(N^2)$) |
| **Anomaly Detection** | 61 daily retail KPI vectors | **Mahalanobis $D^2$** ($\chi^2$) + **$k$-NN ($k=4$)** | Raw `pct_change()` (breaks on `Nov 15` zero outage) |

---

## 2. Empirical Results Summary

### 2.1 Exploration, Data Quality & PCA (`table01`–`table05`, `fig01`–`fig03`)
- **Full Audit:** `42.45M` events (`$229.96M` GMV) in October vs. `67.50M` events (`$275.19M` GMV, `+59.0%` traffic, **`+226.9%` cart surge**) in November. `electronics.smartphone` generates **66.3% (\$334.87M)** of total GMV.
- **Data Quality:** Missing `category_code` (`32.21%`) holds **\$52.81M (10.45% GMV)** → retained as `'unknown'`. Raw monetary $|Z|>3$ (`skew=33.98`) would drop `20.54%` of GMV → stabilized via `log1p` (`skew=0.13`). First 100k chronological rows underestimate Oct cart rate by `-44.3%`. Weekly aggregation cuts revenue CV by `-72.5%` (`1.327 → 0.365`). Equal-width `pd.cut` collapses `99.99%` of buyers into Bin 1, whereas `pd.qcut` builds balanced 25% tiers. **4 PCA components capture 87.5%** of buyer variance.

### 2.2 Longitudinal Spend Regression (`table06`, `fig04`)
Across **91,286 Oct→Nov repeat buyers** (VIF up to **288.57**), linear spend models achieve **moderate out-of-sample explanatory power** ($R^2 = 0.2730$, consistent with zero-leakage individual retail forecasting across consecutive months):

| Model | Best $\alpha$ | Test RMSE | Test $R^2$ | $\sum|\beta_j|$ | Zeroed Features |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **OLS / RidgeCV / LassoCV (Full $n=73\text{k}$)** | 0.0 / 0.45 / 0.0001 | 1.2389 | **0.2730** | 4.307 | 0 / 16 |
| **OLS (Small-Segment $n=400$)** | 0.0000 | 1.2641 | 0.2431 | 7.255 | 0 / 16 |
| **RidgeCV (Small-Segment $n=400$)** | 137.38 | **1.2559** | **0.2530** | **1.289 (-82.2%)** | 0 / 16 |
| **LassoCV (Small-Segment $n=400$)** | 0.0788 | 1.2595 | 0.2486 | **0.779 (-89.3%)** | **11 / 16** |

### 2.3 Live Session Conversion Classification (`table07`–`table08`, `fig05`–`fig06`)
Trained strictly on pre-purchase October clicks (`80k` train / `20k` val) and evaluated out-of-time on **100k November sessions** (`5.58%` buy):

| Model | Oct-Val ROC | **Nov-Test ROC** | Oct-Val PR | **Nov-Test PR** | **Nov-Test F1** | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (150 Trees, d=14)** | **0.7887** | **0.9032** | **0.4165** | **0.5037** | **0.5491** | **0.4434** | 0.7210 |
| **Decision Tree (Entropy, d=6)** | 0.7755 | 0.8948 | 0.3853 | 0.4725 | 0.5275 | 0.3909 | **0.8110** |
| **Logistic Regression (C=10.0)** | 0.7777 | 0.8887 | 0.3705 | 0.4325 | 0.5218 | 0.3865 | 0.8028 |

- **Browse-Only vs. Cart Ablation:** Browse-only features achieve **0.7775 Nov ROC-AUC** (`0.3330` PR-AUC, 6.0× random baseline); adding cart signals lifts Nov PR-AUC by **+51.5%** (`0.5045`).

### 2.4 Market Basket Association (`table09`, `fig07`)
Lift-filtered **FP-Growth** (`Lift >= 1.20` on 29,414 multi-category sessions): `cpu → motherboard` (**Lift = 84.93**, Conf `65.3%`), `subwoofer → car audio player` (**Lift = 19.16**, Conf `41.8%`), `hood → hob` (**Lift = 18.58**), `hob → oven` (**Lift = 17.35**, Conf `56.2%`), `ironing_board → iron` (**Lift = 12.60**, Conf `52.4%`).

### 2.5 Customer Segmentation (`table10`, `fig08`)
- **K-Means ($k=4$, All 697,470 Buyers):** While Silhouette peaks at $k=2$ (`0.239`, coarse two-way split), we select $k=4$ (`Silhouette = 0.193`, SSE elbow) for four commercially distinct personas: `VIP / High-Frequency` (**18.20% buyers → 56.38% GMV = \$284.79M**), `High-Ticket Focused` (`32.90% → 30.11%`), `Mid-Tier Direct` (`18.84% → 9.08%`, purchasing directly in just `4.1` mean views), and `Budget One-Off` (`30.06% → 4.43%`).
- **DBSCAN ($\varepsilon=0.27$, calibrated at the 94th percentile of 15-NN distances):** Isolates the sparsest **4.00%** outer-tail accounts averaging **\$4,947.53** (**9.0×** the core shopper mean of **\$547.52**).

### 2.6 Multivariate Anomaly Detection (`table11`, `fig09`)
Parametric **Mahalanobis $D^2$** ($\chi^2_{df=5, 0.99} = 15.09$) and nonparametric **$k$-NN ($k=4$)** agree closely (**Spearman $\rho = 0.762$**) and flag **7 anomalous days**, led by **Nov 18** ($D^2 = 45.01$, post-sale cliff), **Nov 17** ($D^2 = 40.83$, **\$57.77M single-day peak**), **Nov 16** ($D^2 = 35.76$, launch), and **Nov 15** ($D^2 = 34.55$, **#1 in k-NN = 8.47**, **zero-purchase tracking outage**).

---

## 3. Validity Safeguards, Business Playbook & References

1. **Five Validity Safeguards (`table12`):** Explicit `'unknown'` encoding (saves \$52.81M); stratified full-month sampling (avoids `-44.3%` slice bias); pre-purchase SQL truncation (zero leakage); ROC-AUC/PR-AUC/F1 under `5.58%` imbalance; `Lift >= 1.20` and `log1p` scaling.
2. **Action Playbook:** Live Random Forest checkout nudges (`9.0×` precision lift), VIP retention + B2B reseller tier separation, high-lift checkout bundles (up to `84.9×`), catalog metadata enrichment (`\$52.81M`), and automated daily Mahalanobis outage alerts.

### References
1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / Kaggle.
3. Han, J., Pei, J., & Yin, Y. (2000). Mining Frequent Patterns without Candidate Generation. *ACM SIGMOD*.
4. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). DBSCAN. *KDD-96*.
5. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
