# E-Commerce Session Purchase Prediction on Large-Scale Clickstream Data: An Empirical Study of REES46 (Oct–Nov 2019)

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
| **Task Type** | Supervised Binary Classification (Real-Time Session Conversion Prediction) |
| **Dataset** | REES46 Multi-Category E-Commerce Behavior Logs (`2019-Oct.csv` & `2019-Nov.csv`) |
| **Scale** | **109,950,743** events \| **14.68 GB** raw CSV \| **23.02M** sessions \| **\$505.15M** GMV |
| **Models Benchmarked** | Logistic Regression, Decision Tree (Entropy), Random Forest |
| **Executable Notebook** | [REES46_Data_Mining_Complete_Study.ipynb](../REES46_Data_Mining_Complete_Study.ipynb) (27 cells; 13/13 executed in 22s) |

---

## Abstract

Predicting whether an active online shopping session will convert into a purchase is a high-impact operational problem in digital retail. Using **100% of the October–November 2019 REES46 multi-category e-commerce clickstream dataset** (**109,950,743 events**, **23.02M sessions**, **\$505.15M GMV**), we build a concise, leakage-free classification pipeline grounded in rigorous data preprocessing and out-of-time evaluation.

Because raw clickstream rows represent UI events (`view`, `cart`, `purchase`) rather than independent orders, we aggregate all 14.68 GB out-of-core via DuckDB/Parquet into strictly **pre-purchase session profiles**—truncating every session before its first purchase timestamp (`event_ts < first_purchase_ts`). Our data quality audit demonstrates that naively dropping missing `category_code` records (`32.21%`) would discard **407,643 valid orders worth \$52.81M (10.45% of store GMV)**; retaining them as `'unknown'` preserves full revenue fidelity while filtering only non-positive catalog prices (`price <= 0`, `0.23%`).

Training strictly on October sessions (`80,000` train / `20,000` validation; `6.80%` conversion rate) and evaluating out-of-time on November sessions (`100,000` test; `5.58%` conversion rate), we benchmark three complementary classifiers: **Logistic Regression**, **Decision Tree**, and **Random Forest**. **Random Forest** achieves the best out-of-time performance (**ROC-AUC = 0.9032**, **PR-AUC = 0.5037**, **F1 = 0.5491**, **9.0×** above the random precision baseline), followed by **Decision Tree** (`ROC-AUC = 0.8948`, tuned at `max_depth = 6`) and **Logistic Regression** (`ROC-AUC = 0.8887`). A browse-vs-cart ablation further confirms **0.7775 ROC-AUC** before any cart click occurs, while improved November cart tracking (`+226.9%` cart surge) lifts out-of-time PR-AUC by **+51.5%**.

**Keywords:** E-Commerce Clickstreams, Session Conversion Prediction, REES46, Leakage-Free Feature Engineering, Class Imbalance, Random Forest, Out-of-Time Evaluation.

---

## 1. Introduction & Problem Statement

Online multi-category retailers log millions of daily clicks (`view`, `cart`, `purchase`), yet fewer than 7% of shopping sessions end in a completed order. Accurately identifying high-intent sessions in real time enables targeted checkout interventions—such as shipping incentives or abandoned-cart reminders—without eroding margins on organic buyers.

To keep the study focused, reproducible, and operationally valid, we formulate a single well-defined supervised task: **Binary Session Conversion Classification** (`has_purchase ∈ {0, 1}`), supported by complete data quality verification, strict leakage prevention, out-of-time temporal testing (**Oct → Nov**), and a clean comparison of **three complementary model families** (linear, single-tree, and ensemble).

---

## 2. Dataset Audit & Exploratory Analysis

All 14.68 GB of raw CSV files (`2019-Oct.csv` & `2019-Nov.csv`) were audited out-of-core via DuckDB without modifying `data_raw/` (`table01_full_audit.csv`):

| Metric | October 2019 | November 2019 | Combined / Shift |
| :--- | ---: | ---: | ---: |
| **Total Events** | 42,448,764 | 67,501,979 | **109,950,743** (+59.0%) |
| **Views / Carts / Purchases** | 40.78M / 0.93M / 0.74M | 63.56M / 3.03M / 0.92M | Carts surged **+226.9%** |
| **Unique Users / Sessions** | 3.02M / 9.24M | 3.70M / 13.78M | 23.02M sessions |
| **Gross Merchandise Value (GMV)** | \$229.96M | \$275.19M | **\$505.15M** (+19.7%) |
| **View → Cart / Cart → Purchase** | 2.27% / 80.18% | 4.77% / 30.27% | Cart instrumentation shift |
| **Missing `category_code` GMV** | \$22.92M | \$29.88M | **\$52.81M (10.45% GMV)** |

Key EDA findings (`fig01_eda_price_and_categories.png`, `fig02_daily_gmv_and_funnel_shift.png`):
- **Price Skewness:** Catalog prices are strongly right-skewed (`mean = $290–292`, `median = $163–166`, `max = $2,574`), stabilized via `log1p`.
- **Category Pareto Dominance:** `electronics.smartphone` alone generates **\$334.87M (66.3% of total GMV)**.
- **Store Timeline Shocks:** Daily revenue peaks at **\$57.77M on November 17** (11.4% of two-month GMV in one day), directly following a zero-purchase tracking outage on **November 15**.

---

## 3. Data Preprocessing & Leakage-Free Feature Engineering

Four critical preprocessing decisions guarantee clean, error-free inputs (`table02_data_quality_audit.csv`, `table03_sampling_check.csv`):
1. **Structural Missingness (`'unknown'` vs. `dropna()`):** Retaining missing `category_code` (`32.21%`) and `brand` (`13.94%`) as `'unknown'` preserves **\$52.81M** in valid orders.
2. **Invalid Prices & Duplicates:** Non-positive prices (`price <= 0`, `0.23%`, zero purchases) are removed; exact client double-fires (`0.12%`) are mitigated via distinct counts per session.
3. **Unbiased Stratified Sampling:** Taking the first 100k chronological rows underestimates the October cart rate by **-44.3%** (`1.215%` vs. `2.183%`). We instead draw stratified reservoir samples preserving exact monthly conversion rates (`6.801%` Oct; `5.578%` Nov).
4. **Strictly Pre-Purchase Session Features (Zero Label Leakage):** Using SQL window functions, all 17 session predictors—views, distinct products/categories/brands, views-per-product, price statistics, pre-purchase duration, category flags, missingness ratio, returning-user history, time-of-day, and pre-purchase cart indicators—are computed **strictly prior to `first_purchase_ts`**. Skewed counts, prices, and durations are transformed via `log1p`, and `StandardScaler` is fitted exclusively on the October training split.

---

## 4. Modeling & Empirical Results

We compare **three complementary classifiers**—tuning hyperparameters and F1 thresholds strictly on October Validation (`20,000` sessions) and evaluating once out-of-time on November (`100,000` sessions). Sweeping Decision Tree depth from `1` to `22` (`fig03_decision_tree_tuning_and_rules.png`) confirms classic overfitting beyond **`max_depth = 6`** (`Oct-Val ROC-AUC = 0.7755`).

**Table 1: Out-of-Time Session Conversion Benchmark (80k Oct Train → 100k Nov Test)** *(Source: `table05_classification_results.csv`, `fig04_roc_pr_and_confusion_matrix.png`)*

| Model | Oct-Val ROC-AUC | **Nov-Test ROC-AUC** | Oct-Val PR-AUC | **Nov-Test PR-AUC** | **Nov-Test F1** | Precision | Recall | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (150 Trees, d=14)** | **0.7887** | **0.9032** | **0.4165** | **0.5037** | **0.5491** | **0.4434** | 0.7210 | **0.9339** |
| **Decision Tree (Entropy, d=6)** | 0.7755 | 0.8948 | 0.3853 | 0.4725 | 0.5275 | 0.3909 | **0.8110** | 0.9190 |
| **Logistic Regression (C=10.0)** | 0.7777 | 0.8887 | 0.3705 | 0.4325 | 0.5218 | 0.3865 | 0.8028 | 0.9179 |

**Ablation & Interpretability (`table06_ablation_browse_vs_cart.csv`, `fig05_feature_importance_and_ablation.png`):**
- **Top Predictors:** `cart_to_view_ratio`, `log_pre_carts`, `has_pre_cart`, `views_per_product`, and `log_pre_duration`.
- **Browse-Only vs. Cart-Inclusive:** Even without any cart click, Random Forest achieves **0.7775 Nov ROC-AUC** (`0.3330` PR-AUC, 6.0× random baseline). Including cart signals lifts Nov PR-AUC by **+51.5%** to **0.5045** because improved November cart logging cut untracked-cart purchases among returning visitors from `4.76%` down to `0.98%` (`table04_session_crosstab.csv`).

---

## 5. Business Recommendations, Validity & Conclusion

1. **Deploy Real-Time Conversion Scoring:** Random Forest identifies converting sessions at **9.0× precision lift** (`PR-AUC = 0.5037`, catching `4,022 / 5,578` buyers at `44.3%` precision), enabling targeted free-shipping or checkout prompts.
2. **Enable Early Browse-Stage Nudges:** Browse-only features (`0.7775` AUC) allow proactive product recommendations before users even touch the cart.
3. **Enrich Uncategorized Catalog SKUs:** Resolving missing `category_code` tags recovers visibility over **\$52.81M (10.45% of store GMV)**.
4. **Monitor Funnel Telemetry:** Automated daily tracking alerts prevent blind spots like the November 15 purchase-logging outage.

### References
1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / Kaggle.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
