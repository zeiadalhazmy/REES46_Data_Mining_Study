# Multi-Granularity Behavioral Analytics on Large-Scale E-Commerce Clickstreams: An Empirical Study of REES46 (Oct–Nov 2019)

### Research Team

| # | Author |
| :-: | :--- |
| 1 | **Zeiad Ali Aiedh Merei** |
| 2 | **Ayman Redwan Almtrei** |
| 3 | **Mohammed Rashad Abass** |
| 4 | **Azan Sami Haider Alaswadi** |
| 5 | **Mohammed Hamoud Zabara** |
| 6 | **Mohammed Abdulfatah Almekhlafi** |
| 7 | **Akram Alnowirah** |

### Study Profile

| Attribute | Specification |
| :--- | :--- |
| **Domain** | Applied Data Mining, E-Commerce Behavioral Analytics, and Predictive Modeling |
| **Dataset** | REES46 Multi-Category Store Logs (`2019-Oct.csv` & `2019-Nov.csv`, 109.95M events, 14.68 GB) |
| **Executable Notebook** | [REES46_Data_Mining_Complete_Study.ipynb](../REES46_Data_Mining_Complete_Study.ipynb) (80 cells; 47/47 executed) |
| **Empirical Artifacts** | 17 publication-resolution figures (`outputs/figures/`) and 19 verified tables (`outputs/tables/`) |

---

## Abstract

Large-scale e-commerce clickstream logs present a challenging testbed for classical and modern data mining pipelines because individual rows represent fine-grained user-interface events rather than independent customers or orders. Applying off-the-shelf algorithms indiscriminately to raw event logs frequently induces severe methodological failures—including catastrophic deletion of informative missing records, post-purchase label leakage, chronological sampling bias, popularity-dominated association rules, and $O(N^2)$ computational intractability. 

In this study, we design and execute a complete, leakage-free **multi-granularity data mining framework** grounded in *Tan, Steinbach, Karpatne, & Kumar (2nd Ed.)* across **100% of the October–November 2019 REES46 multi-category e-commerce dataset** (**109,950,743 clickstream events**, **14.68 GB**, **23.02 million sessions**, and **\$505.15 million** in Gross Merchandise Value). Using an out-of-core columnar DuckDB/Parquet architecture, we align each data mining paradigm—Exploration, Preprocessing & PCA, Regularized Regression, Supervised Classification, FP-Growth Association Mining, Multi-Family Clustering, and Multivariate Anomaly Detection—with its mathematically appropriate analytical unit.

Our empirical investigation yields six key findings: **(1)** Naively applying `dropna()` to missing `category_code` values (32.21% of events) would discard 407,643 valid orders worth **\$52.81 million (10.45% of store GMV)**, whereas explicit `"unknown"` encoding preserves full revenue fidelity. **(2)** Longitudinal customer spend forecasting on **91,286 Oct→Nov repeat buyers** exhibits extreme behavioral multicollinearity (VIF up to **288.57**), where OLS suffers weight blow-up under small-sample stress while `RidgeCV` and `LassoCV` cut $L_1$ weight norms by 82%–89% and improve out-of-sample $R^2$ (full-cohort $R^2 = 0.2730$). **(3)** Leakage-free pre-purchase session conversion modeling trained strictly on October and tested out-of-time on November achieves **ROC-AUC = 0.9031** and **PR-AUC = 0.5045** (`Random Forest`) alongside **F1 = 0.5564** (`HistGradientBoosting`), while an ablation study uncovers an instrumentation-driven **+226.9% November cart surge** that raised out-of-time PR-AUC by +48.5% relative to browse-only predictors. **(4)** Lift-filtered FP-Growth discovers genuine non-trivial product complementarity—including `cpu → motherboard` (**Lift = 84.93**, Confidence = 65.3%), `subwoofer → car audio player` (**Lift = 19.16**), and the kitchen appliance triad `hood / hob / oven` (**Lift = 17.35–18.58**). **(5)** K-Means customer segmentation across all **697,470 buyers** reveals extreme Pareto concentration where **18.20% VIP/High-Frequency buyers generate 56.38% of GMV (\$284.79M)**, while DBSCAN isolates 4.00% extreme outlier accounts spending **9.0×** the core shopper mean (\$4,947.53 vs. \$547.52), and Group Average hierarchical clustering attains the highest cophenetic fidelity (**0.8062**) across the top 30 product categories. **(6)** Parametric Mahalanobis $D^2$ and nonparametric $k$-NN anomaly detection ($\rho = 0.762$) jointly detect both the **November 17 mega-sale surge (\$57.77M single-day GMV; 11.4% of two-month sales)** and a previously overlooked **November 15 purchase-tracking outage (`0` recorded purchases despite 5.74M views and 483k carts)**.

**Keywords:** E-Commerce Clickstream Mining, REES46 Dataset, Leakage-Free Session Conversion, Regularized CLV Regression, FP-Growth Market Basket Analysis, RFM-B Customer Segmentation, Mahalanobis Anomaly Detection, Avoiding False Discoveries.

---

## 1. Introduction

### 1.1 Background and Motivation
Modern multi-category digital retail platforms record tens of millions of fine-grained clickstream interactions (`view`, `cart`, `purchase`) every month. Transforming these raw event streams into actionable commercial intelligence—such as real-time checkout intervention, customer lifetime value (CLV) forecasting, cross-sell merchandising bundles, behavioral customer personas, and operational outage detection—requires integrating multiple complementary data mining paradigms within a coherent analytical architecture.

Despite the abundance of public notebooks and exploratory analyses on e-commerce datasets, most applied studies exhibit at least one of two critical weaknesses:
1. **Fragmented scope:** Focusing narrowly on a single isolated model (e.g., fitting a classifier on a small slice) without connecting preprocessing, dimensionality reduction, unsupervised segmentation, association mining, and anomaly detection into a unified business narrative.
2. **Methodological pitfalls (*False Discoveries*):** Treating raw clickstream rows as independent IID samples, dropping missing metadata without auditing revenue loss, leaking post-purchase clicks into session features, evaluating imbalanced conversion models via Accuracy alone, or reporting popularity-driven association rules (`X → smartphone`) as genuine cross-sell discoveries.

### 1.2 Research Questions
Grounded directly in the theoretical curriculum of *Tan, Steinbach, Karpatne, & Kumar (2nd Ed.)* (Chapters 1–10), this study addresses five concrete research questions on the full October–November 2019 REES46 dataset:
- **RQ1 (Data Quality & Representation):** How do structural missingness, heavy-tailed price/spend skewness, chronological sampling, temporal aggregation, and discretization choices affect statistical fidelity in large-scale clickstream logs?
- **RQ2 (Longitudinal Spend Forecasting & Multicollinearity):** To what extent can October behavioral and RFM features forecast November spend among repeat buyers without temporal leakage, and how do $L_2$ (`Ridge`) and $L_1$ (`Lasso`) regularization mitigate behavioral multicollinearity?
- **RQ3 (Leakage-Free Conversion Prediction & Covariate Shift):** How accurately can diverse supervised classifiers (Trees, Linear, k-NN, RBF-SVM, Ensembles) predict session conversion using *strictly pre-purchase* clicks under an out-of-time October→November split, and how does the November funnel shift affect generalization?
- **RQ4 (Unsupervised Structure & Cross-Sell Complementarity):** What latent customer personas, product-category taxonomies, and non-trivial multi-category/brand cross-sell bundles emerge when clustering and FP-Growth are matched to their optimal analytical granularities?
- **RQ5 (Multivariate Operational Anomaly Detection):** Can parametric (Mahalanobis $D^2$) and nonparametric ($k$-NN) detectors reliably flag major commercial shocks, tracking outages, and abnormal high-velocity shopping sessions?

---

## 2. Theoretical Framework & Related Work

### 2.1 Theoretical & Methodological Foundation (Tan, Steinbach, Karpatne, & Kumar, 2019)
Our analytical architecture synthesizes seven core data mining paradigms formalized by Tan, Steinbach, Karpatne, & Kumar (2019):
- **Data Exploration & Preprocessing:** Distributional moments, correlation, parallel coordinates, missing-value semantics, Z-score outlier sensitivity, deduplication, temporal variance reduction via aggregation, unbiased vs. biased sampling, equal-width vs. equal-frequency discretization, and Principal Component Analysis (PCA).
- **Regression & Regularization:** Ordinary Least Squares (OLS), variance inflation under correlated attributes, $L_2$ Ridge shrinkage, $L_1$ Lasso sparsity, and $k$-fold cross-validated hyperparameter selection.
- **Classification & Generalization:** Contingency tables, Information Gain (`entropy`) decision trees, bias-variance overfitting curves, instance-based $k$-NN, linear margin/probabilistic models (Linear SVM, Logistic Regression), nonlinear RBF-SVM, and ensemble learning (Bagging, AdaBoost, Random Forest, Gradient Boosting).
- **Association Analysis:** Frequent itemset generation via FP-Growth and objective interestingness evaluation (`Support`, `Confidence`, `Lift`, `Conviction`) to guard against high-support item dominance.
- **Cluster Analysis:** Prototype-based K-Means (SSE Elbow + Silhouette), density-based DBSCAN (noise isolation), agglomerative Hierarchical Clustering (Single, Complete, Average, Ward + Cophenetic Correlation), and graph-based Spectral Clustering (Adjusted Rand Index comparison).
- **Anomaly Detection:** Parametric Multivariate Gaussian Mahalanobis distance ($\chi^2$ critical testing) versus model-free $k$-NN distance scoring.
- **Avoiding False Discoveries:** Explicit safeguards against data leakage, sampling artifacts, base-rate fallacies, and distribution shift.

### 2.2 Related Research on the REES46 Multi-Category Dataset
Originally published through the Open CDP project by REES46 and curated on Kaggle by Kechinov (2019), the October–November 2019 multi-category store logs serve as a major benchmark in digital retail analytics because they represent a pre-pandemic baseline culminating in intense November promotional activity. Prior studies have leveraged REES46 for:
- **Customer Segmentation & Extended RFM (RFM-B):** Recent retail intelligence studies extend classical Recency–Frequency–Monetary modeling with behavioral clickstream dimensions (conversion rate, category breadth, and browsing intensity) to guide marketing resource allocation.
- **Purchasing Behavior & Machine Learning (OPAM):** Roychowdhury, Alareqi, & Li (*IJCNN*) applied supervised and unsupervised learning to REES46 user journeys to separate casual browsers from high-intent buyer cohorts.
- **Session-Based Recommendation & Implicit Feedback:** Sequential recommendation benchmarks (e.g., Hidasi & Czapp, *ACM*) utilize REES46 clickstreams to evaluate next-item prediction and implicit feedback ranking.

Our study complements this literature by delivering an **end-to-end, fully audited multi-module benchmark** on 100% of both months (`109.95M` events) while explicitly diagnosing instrumentation shifts (`Nov 15` purchase outage and `+226.9%` cart surge) that are frequently overlooked in single-model benchmarks.

---

## 3. Dataset Description & Multi-Granularity Engineering Architecture

### 3.1 Full-Population Audit (109,950,743 Events)
Table 1 summarizes the exact full-population metrics computed directly across 100% of `2019-Oct.csv` (5.67 GB) and `2019-Nov.csv` (9.01 GB) without sampling error.

**Table 1: Exact Full-Population Overview of REES46 (Oct–Nov 2019)** *(Source: `outputs/tables/table01_full_audit.csv`)*

| Metric | October 2019 | November 2019 | Combined / Shift |
| :--- | ---: | ---: | ---: |
| **Total Clickstream Events** | 42,448,764 | 67,501,979 | **109,950,743** (+59.0%) |
| **View Events** | 40,779,399 | 63,556,110 | 104,335,509 (+55.9%) |
| **Cart Events** | 926,516 | 3,028,930 | 3,955,446 (**+226.9%**) |
| **Purchase Events** | 742,849 | 916,939 | 1,659,788 (+23.4%) |
| **Unique Users** | 3,022,290 | 3,696,117 | 1,401,758 cross-month overlap |
| **Unique Sessions** | 9,244,421 | 13,776,050 | 23,020,471 (+49.0%) |
| **Gross Merchandise Value (GMV)** | \$229,957,502.27 | \$275,194,890.50 | **\$505,152,392.77** (+19.7%) |
| **Mean / Median Price (USD)** | \$290.32 / \$162.93 | \$292.46 / \$165.77 | Stable catalog pricing |
| **View → Cart Rate (%)** | 2.27% | 4.77% | **+110% relative jump** |
| **View → Purchase Rate (%)** | 1.82% | 1.44% | -20.9% relative |
| **Cart → Purchase Rate (%)** | 80.18% | 30.27% | **Regime shift in cart logging/use** |
| **Missing `category_code` Rows** | 13,515,609 (31.84%) | 21,898,171 (32.44%) | 35,413,780 (**32.21%**) |
| **GMV in Missing `category_code`** | \$22,924,937.13 | \$29,880,506.68 | **\$52,805,443.81 (10.45% GMV)** |
| **Non-Positive Price Rows (`<= 0`)** | 68,673 (0.16%) | 188,088 (0.28%) | 256,761 (0.23%) |

### 3.2 Out-of-Core Engineering & Granularity-Task Alignment
Because loading 14.68 GB of raw CSV text into Pandas exceeds typical workstation memory, raw logs were ingested once via DuckDB (`threads=12`, `preserve_insertion_order=false`) into Snappy-compressed columnar Parquet partitions (`4.77 GB` total, **3.08× compression**), leaving `data_raw/` strictly immutable. From this warehouse, we materialized five clean, leakage-free analytical granularities:

1. **Event-Level Audit & Representative Sample (`events_sample_200k.parquet`):** Full-population SQL totals paired with a 200k reservoir sample for interactive Pandas exploration and quality checks.
2. **Time-Series Views (`hourly_kpis.parquet`, $n=1,464$; `daily_kpis.parquet`, $n=61$):** For temporal variance-reduction analysis and multivariate daily anomaly detection .
3. **Leakage-Free Pre-Purchase Sessions (`sessions_oct_100k.parquet`, `sessions_nov_100k.parquet`):** Computed via SQL window functions (`MIN(CASE WHEN event_type='purchase' THEN event_ts END) OVER (PARTITION BY user_session)`) so every session feature aggregates **strictly events prior to the first purchase timestamp** (`pre_events > 0`), stratified to exact population base rates (**6.801%** in October; **5.578%** in November).
4. **Customer RFM-B Views (`repeat_buyers_oct_nov.parquet`, $n=91,286$; `buyers_rfmb.parquet`, $n=697,470$):** Strictly separating October predictors from November spend targets for Regression , and profiling all two-month buyers for PCA, K-Means, and DBSCAN .
5. **Category & Market-Basket Views (`category_profiles.parquet`, $n=129$; `baskets_session_cat`, $n=29,414$; `baskets_user_cat`, $n=93,932$; `baskets_session_brand`, $n=59,258$):** Enabling readable Hierarchical/Spectral merchandising taxonomies and Lift-filtered FP-Growth cross-sell mining .

---

## 4. Methodology & Experimental Design

### 4.1 Preprocessing & Transformation Protocol
- **Structural Missingness:** Missing `category_code` and `brand` are recoded as `"unknown"` rather than dropped; `price <= 0` records (0.23%, zero purchases) are excluded from economic/ML models; `user_session IS NULL` (only 12 rows out of 109.95M) are excluded from session aggregations.
- **Skewness & Scaling:** Heavy-tailed monetary and count variables undergo $x' = \log(1 + x)$ transformation before Z-score standardization ($z = (x' - \mu)/\sigma$) for PCA, regularized linear models, distance-based classifiers ($k$-NN, SVM), clustering, and Mahalanobis scoring.

### 4.2 Longitudinal Spend Regression
Among all $N = 91,286$ repeat buyers purchasing in both October and November, we model $y_i = \log(1 + \text{NovSpend}_i)$ from 16 strictly October-only standardized predictors (80/20 split: $n_{\text{train}} = 73,028$, $n_{\text{test}} = 18,258$). Multicollinearity is quantified via Variance Inflation Factor ($\text{VIF}_j = 1 / (1 - R_j^2)$). We compare OLS against $L_2$-regularized Ridge ($\min_\beta \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2$) and $L_1$-regularized Lasso ($\min_\beta \frac{1}{2n}\|y - X\beta\|_2^2 + \alpha \|\beta\|_1$) selected via 5-fold cross-validation (`RidgeCV`, `LassoCV`), both on the full training set and on an explicit small-sample multicollinearity stress test ($n = 400$).

### 4.3 Out-of-Time Session Conversion Classification
Models train on 80,000 October sessions, select hyperparameters and optimal F1 decision thresholds strictly on 20,000 held-out October validation sessions (zero test peeking), and are evaluated out-of-time on 100,000 November sessions. Because positive class prevalence is **5.58%**, we prioritize **ROC-AUC**, **Precision-Recall AUC (Average Precision)**, and **F1-score** over raw Accuracy. Nine classifiers span four major supervised families: tuned Entropy Decision Tree, $k$-NN ($k$ tuned on 25k stratified train), L2 Logistic Regression ($C$ tuned), Calibrated Linear SVM, Nonlinear RBF-SVM (8k stratified train illustrating $O(N^2)$ scalability), Bagging, AdaBoost, Random Forest, and HistGradientBoosting. An explicit **Browse-Only vs. Cart-Inclusive ablation** quantifies the impact of November's cart regime shift.

### 4.4 Association Analysis, Multi-Family Clustering & Anomaly Detection
- **FP-Growth Association Mining:** Executed at `min_support = 0.004`, `min_confidence = 0.10`, and filtered strictly by $\text{Lift}(A \to B) = \frac{P(A \cap B)}{P(A)P(B)} \ge 1.20$ to remove popularity-driven rules.
- **Multi-Family Clustering:** K-Means ($k$ evaluated over $1..8$ via SSE Elbow and Silhouette; final $k=4$ fitted on all 697,470 buyers); DBSCAN ($\varepsilon$ selected at the 94th percentile of the 15-NN distance curve in 2D PCA space); Hierarchical Clustering (Single, Complete, Average, Ward evaluated by Cophenetic Correlation & Silhouette on the top 30 categories); Spectral Clustering (`nearest_neighbors`, $k=4$) benchmarked against K-Means via Adjusted Rand Index (ARI).
- **Multivariate Anomaly Detection:** Because `2019-11-15` recorded zero purchases (which causes division-by-zero under raw `%` changes), daily multivariate deltas are computed as $\Delta_t = \log(1 + \mathbf{x}_t) - \log(1 + \mathbf{x}_{t-1})$ across 5 KPIs (`views`, `carts`, `purchases`, `revenue`, `view_to_purchase_rate`). Parametric **Mahalanobis distance** $D_M^2(\Delta_t) = (\Delta_t - \hat{\boldsymbol{\mu}})^\top \hat{\boldsymbol{\Sigma}}^{-1} (\Delta_t - \hat{\boldsymbol{\mu}})$ is tested against $\chi^2_{df=5, 0.99} = 15.09$, and cross-validated against nonparametric **$k$-NN distance ($k=4$)** via Spearman rank correlation $\rho$. Session-level Mahalanobis scoring ($\chi^2_{df=4, 0.999}$) flags high-velocity abnormal sessions.

---

## 5. Empirical Results & Comparative Analysis

### 5.1 Data Exploration: Skewness, Concentration & Funnel Shift
Product prices are strongly right-skewed (`mean = $290–292`, `median = $163–166`, `max = $2,574.07`), stabilized cleanly under $\log_{10}(\text{price})$ (Figure 1; see `outputs/figures/fig01_price_histograms.png` and `fig02_price_boxplot.png`). Revenue follows an extreme Pareto distribution (`fig03_top10_categories_gmv.png`): **`electronics.smartphone` alone accounts for \$334.87M (66.3% of total store GMV)**, followed by uncategorized `"unknown"` items (\$52.81M, 10.45%), TVs (\$20.88M, 4.13%), and notebooks (\$19.66M, 3.89%).

Across the 697,470 buyers (`table02_rfmb_correlation.csv`), log-`views` and log-`sessions` are tightly correlated ($r = 0.898$), as are log-`monetary` and log-`avg_order_item_price` ($r = 0.856$), whereas `conversion_rate` correlates negatively with `views` ($r = -0.705$)—revealing that high-intent buyers purchase with fewer exploratory views. Parallel coordinates (`fig04_parallel_coordinates.png`) visually confirm monotonic separation across the four customer spend quartiles (`Q1`–`Q4`).

### 5.2 Preprocessing Audit, Aggregation, Sampling, Discretization & PCA
Empirical testing validates four critical preprocessing decisions:
1. **Outlier Z-Score Sensitivity (`table03_outlier_zscore.csv`):** Raw buyer monetary spend exhibits extreme skewness (**33.98**); flagging $|Z| > 3$ in raw dollars removes just **0.96%** of buyers who account for **20.54% of total GMV**. Applying `log1p` collapses skewness from **33.98 → 0.13**, restricting $|Z| > 3$ to only **0.34%** of extreme accounts.
2. **Temporal Aggregation Variance Reduction (`table04_aggregation_cv.csv`, `fig05_temporal_aggregation.png`):** Aggregating revenue from **Hourly** ($n=1,464$, mean \$345k, **CV = 1.327**) to **Daily** ($n=61$, mean \$8.28M, **CV = 0.831**) to **Weekly** ($n=9$, mean \$56.13M, **CV = 0.365**) reduces relative volatility by **72.5%**.
3. **Chronological Sampling Bias (`table05_sampling_bias.csv`):** Comparing the first 100,000 rows of `2019-Oct.csv` against the exact 42.45M October population confirms severe bias—cart rate drops by **44.3% relative** (`1.215%` vs. `2.183%`) and purchase rate drops from `1.750%` to `1.655%`—whereas random sampling matches population parameters closely (`2.218%` cart, `1.710%` purchase, mean price \$289.05 vs. \$290.32).
4. **Discretization & PCA (`table06_pca_loadings.csv`, `fig06_pca_scree.png`):** Equal-width `pd.cut` collapses **697,417 of 697,470 buyers (99.992%)** into Bin 1 (`<$86,039`), whereas equal-frequency `pd.qcut` creates four clean ~174.4k quartiles (`≤$118.38`, `$118.38–$257.15`, `$257.15–$669.23`, `>$669.23`). PCA on 9 standardized RFM-B features captures **40.3%**, **25.7%**, **12.7%**, and **8.9%** variance in PC1–PC4 (**87.5% cumulative in 4 components**), cleanly interpreting **PC1** as *Browsing & Engagement Volume* (`views = 0.483`, `sessions = 0.480`, `distinct_categories = 0.424`), **PC2** as *Monetary Value & Ticket Size* (`monetary = 0.595`, `avg_order_item_price = 0.520`), and **PC3** as *Recency* (`recency_days = 0.654`).

### 5.3 Longitudinal Spend Regression: Multicollinearity & Regularization
Variance Inflation Factor diagnostics (`table07_regression_vif.csv`) expose severe multicollinearity among October clickstream counts and monetary variables: `log_oct_spend` (**VIF = 288.57**), `log_oct_avg_purch_price` (**166.68**), `log_oct_views` (**151.59**), `log_oct_events` (**148.57**), and `log_oct_purchases` (**88.59**).

**Table 2: Longitudinal Regression Performance — Forecasting $\log(1+\text{Nov Spend})$ from October Features ($N=91,286$ Repeat Buyers)** *(Source: `outputs/tables/table08_regression_results.csv`, `fig07_ols_true_vs_pred.png`, `fig08_ridge_regularization_curve.png`)*

| Model | Best $\alpha$ | Train RMSE | Test RMSE | Test $R^2$ | $\sum \|\beta_j\|$ ($L_1$ Norm) | Zeroed Features |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **OLS (Full $n=73,028$)** | 0.00000 | 1.2539 | 1.2390 | 0.2729 | 4.471 | 0 / 16 |
| **RidgeCV (Full $n=73,028$)** | 0.45204 | 1.2539 | 1.2390 | 0.2729 | 4.461 | 0 / 16 |
| **LassoCV (Full $n=73,028$)** | 0.00010 | 1.2539 | **1.2389** | **0.2730** | 4.307 | 0 / 16 |
| **OLS (Stress $n=400$)** | 0.00000 | 1.2500 | 1.2641 | 0.2431 | **7.255** | 0 / 16 |
| **RidgeCV (Stress $n=400$)** | 137.382 | 1.2693 | **1.2559** | **0.2530** | **1.289** (-82.2%) | 0 / 16 |
| **LassoCV (Stress $n=400$)** | 0.07880 | 1.2828 | 1.2595 | 0.2486 | **0.779** (-89.3%) | **11 / 16** |

**Key Insight:** On the massive full cohort ($n=73,028$), high sample size naturally absorbs OLS variance ($R^2 = 0.2730$—strong for zero-leakage individual retail spend forecasting across consecutive months). However, in the small-sample regime ($n=400$, typical of niche sub-categories or new stores), severe VIF causes unregularized OLS weights to inflate to **7.255** and degrade generalization ($R^2 = 0.2431$). `RidgeCV` ($\alpha = 137.4$) shrinks total weight magnitude by **82.2%** and lifts $R^2$ to **0.2530**, while `LassoCV` ($\alpha = 0.079$) performs automatic feature selection—eliminating **11 of 16 redundant predictors** while still outperforming OLS ($R^2 = 0.2486$).

### 5.4 Leakage-Free Session Conversion Classification & Covariate Shift
The contingency table (`table09_session_crosstab.csv`) uncovers the structural mechanism behind the Oct→Nov shift: in October, **4.76%** of returning sessions with *no recorded pre-purchase cart* still resulted in a purchase (partial cart-logging omission), whereas in November that rate fell 4.8× to **0.98%** as cart logging became more comprehensive—simultaneously shifting `has_pre_cart = 1` conversion from **51.60% / 49.41%** (new/returning) to **38.75% / 36.74%**.

Sweeping Decision Tree depth from `1` to `25` (`fig10_dt_overfitting_curve.png`) confirms the classical bias-variance curve: training ROC-AUC rises monotonically toward `0.95+` while October Validation ROC-AUC peaks cleanly at **`max_depth = 6` (`0.7755`)** before declining due to overfitting.

**Table 3: Out-of-Time Session Conversion Benchmark (Trained on Oct 2019 → Tested on 100k Nov 2019 Sessions)** *(Source: `outputs/tables/table10_classification_benchmark.csv`, `fig09_decision_tree_top3.png`, `fig11_classification_roc_pr.png`)*

| Rank | Classifier | Train Scope | Oct-Val ROC-AUC | **Nov-Test ROC-AUC** | Oct-Val PR-AUC | **Nov-Test PR-AUC** | **Nov-Test F1** | Nov-Test Acc |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Random Forest (120 Trees)** | 80k Oct | 0.7885 | **0.9031** | **0.4170** | **0.5045** | 0.5472 | 0.9325 |
| 2 | **HistGradientBoosting** | 80k Oct | **0.7933** | **0.9030** | 0.4079 | 0.4929 | **0.5564** | **0.9400** |
| 3 | **Bagging (40 Trees)** | 80k Oct | 0.7871 | 0.9009 | 0.4107 | 0.4990 | 0.5497 | 0.9354 |
| 4 | **k-NN ($k=51$)** | 25k Oct | 0.7671 | 0.8983 | 0.3803 | 0.4749 | 0.5279 | 0.9205 |
| 5 | **Decision Tree (Entropy, $d=6$)** | 80k Oct | 0.7755 | 0.8948 | 0.3853 | 0.4725 | 0.5275 | 0.9190 |
| 6 | **AdaBoost (60 Trees)** | 80k Oct | 0.7815 | 0.8948 | 0.3944 | 0.4767 | 0.5206 | 0.9168 |
| 7 | **Linear SVM ($C=0.1$)** | 80k Oct | 0.7780 | 0.8888 | 0.3762 | 0.4452 | 0.5148 | 0.9131 |
| 8 | **Logistic Regression ($C=10$)** | 80k Oct | 0.7777 | 0.8887 | 0.3705 | 0.4325 | 0.5218 | 0.9179 |
| 9 | **Nonlinear SVM (RBF)** | 8k Oct | 0.7009 | 0.8280 | 0.3525 | 0.4547 | 0.5256 | 0.9264 |

**Ablation & Instrumentation Discovery (`table11_covariate_shift_ablation.csv`):**
- **Browse-Only (`No Cart`):** Achieves **0.7325** (Oct-Val) → **0.7805** (Nov-Test) ROC-AUC and **0.3339** Nov PR-AUC (6.0× above the `0.0558` base rate!), proving strong early intent before a customer ever touches the cart.
- **Full Pre-Purchase (`+Cart`):** Achieves **0.7937** (Oct-Val) → **0.9028** (Nov-Test) ROC-AUC and **0.4957** Nov PR-AUC (**+48.5% relative gain in Average Precision**). Crucially, out-of-time November performance *improves* over October because improved November cart instrumentation reduced untracked-cart noise (`4.76% → 0.98%`).
- **Scalability vs. Accuracy Trade-off:** Tree ensembles (`Random Forest`, `HistGradientBoosting`) dominate every metric while scaling cleanly to 80k+ rows in seconds, whereas `Nonlinear RBF-SVM` required 27.8 seconds even when downsampled to 8k rows and trailed by `-7.5` ROC-AUC points.

### 5.5 Market Basket Association Rules via FP-Growth
Mining 29,414 multi-category sessions, 93,932 multi-category buyers, and 59,258 multi-brand sessions with strict `Lift >= 1.20` filtering surfaces **30 high-complementarity session category rules** (`table12_assoc_session_cat.csv`, `fig12_association_top_rules.png`) completely free of smartphone popularity bias:

**Table 4: Top Actionable Cross-Sell Rules Discovered via FP-Growth (Lift-Filtered)** *(Sources: `table12`, `table13`, `table14`)*

| Scope | Antecedent → Consequent | Support | Confidence | **Lift** | Conviction | Commercial Interpretation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Session Cat | `computers.components.cpu` → `motherboard` | 0.0047 | 65.26% | **84.93** | 2.86 | DIY PC builders (mandatory compatibility bundle) |
| Session Cat | `electronics.audio.subwoofer` → `auto.accessories.player` | 0.0084 | 41.75% | **19.16** | 1.68 | Car audio upgrade bundle |
| Session Cat | `appliances.kitchen.hood` → `appliances.kitchen.hob` | 0.0052 | 36.07% | **18.58** | 1.53 | Built-in kitchen renovation triad (1) |
| Session Cat | `appliances.kitchen.hob` → `appliances.kitchen.oven` | 0.0109 | 56.22% | **17.35** | 2.21 | Built-in kitchen renovation triad (2) |
| Session Cat | `appliances.ironing_board` → `appliances.iron` | 0.0061 | 52.35% | **12.60** | 2.01 | Household garment-care bundle |
| Customer Cat | `appliances.kitchen.refrigerators` → `washer` | 0.0158 | 20.59% | **2.00** | 1.13 | New-home appliance lifecycle retargeting |
| Customer Cat | `electronics.clocks` → `electronics.audio.headphone` | 0.0353 | 28.15% | **1.45** | 1.12 | Wearable & personal audio ecosystem |
| Session Brand | `lenovo` → `acer` | 0.0041 | 16.71% | **5.92** | 1.17 | Multi-brand laptop resellers / B2B procurement |
| Session Brand | `apple` → `samsung` | 0.1363 | 51.32% | **1.26** | 1.22 | Multi-brand tech households & resellers |

### 5.6 Multi-Family Cluster Analysis: Customer Personas & Category Taxonomy
**Customer Segmentation (`K-Means`, $k=4$, All 697,470 Buyers — `table15_kmeans_personas.csv`, `fig13_kmeans_elbow.png`):**

| Customer Persona | Buyers | Buyer Share | Total GMV | **GMV Share** | Mean Spend | Mean Freq | Mean Recency | Mean Views |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Budget One-Off** | 209,682 | 30.06% | \$22.39M | **4.43%** | \$106.78 | 1.36 | 26.3 d | 78.1 |
| **Mid-Tier Recent** | 131,402 | 18.84% | \$45.86M | **9.08%** | \$349.04 | 1.37 | 28.1 d | 4.1 |
| **High-Ticket Focused** | 229,437 | 32.90% | \$152.11M | **30.11%** | \$662.98 | 1.64 | 25.8 d | 23.3 |
| **VIP / High-Frequency** | 126,949 | **18.20%** | \$284.79M | **56.38%** | **\$2,243.32** | **6.45** | **15.6 d** | 138.7 |

- **DBSCAN Density Isolation (`fig15_dbscan_buyers.png`):** At $\varepsilon = 0.27$ (`min_samples=15`) in 2D PCA space, DBSCAN isolates **4.00%** sparse noise/outlier buyers whose average spend is **\$4,947.53**—**9.0× higher** than dense core shoppers (**\$547.52**)—identifying wholesale/reseller accounts that distort centroid models.
- **Hierarchical & Spectral Category Taxonomy (`table16_hierarchical_linkages.csv`, `fig14_hierarchical_dendrogram.png`, `fig16_spectral_categories.png`):** Across the Top 30 Product Categories, **Group Average** linkage achieves the highest **Cophenetic Correlation (0.8062)** and **Silhouette Score (0.2871)**, outperforming Single (0.7420), Ward (0.6288), and Complete (0.4981). Spectral Clustering (`Silhouette = 0.182`) shows moderate structural agreement with K-Means (`Silhouette = 0.215`, **ARI = 0.417**), cleanly separating high-price low-conversion durables (sofas, refrigerators, washers) from high-velocity electronics (smartphones, headphones).

### 5.7 Multivariate Anomaly Detection: Outages, Mega-Sales & Abnormal Sessions
Parametric Mahalanobis $D^2$ and nonparametric $k$-NN ($k=4$) show strong cross-method agreement (**Spearman $\rho = 0.762$**) and flag **7 anomalous days** exceeding $\chi^2_{df=5, 0.99} = 15.09$ (`table17_daily_anomalies.csv`, `fig17_daily_anomalies.png`):

**Table 5: Top 7 Anomalous Retail Days Flagged by Mahalanobis $D^2$ ($p < 0.01$) and $k$-NN ($k=4$)**

| Date | Views | Carts | Purchases | Daily GMV | Mahalanobis $D^2$ | $k$-NN ($k=4$) | Diagnosed Operational Event |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **2019-11-18** | 1,909,778 | 83,197 | 28,537 | \$8.25M | **45.01** | 7.77 | Post-mega-sale cliff (-85.7% GMV reversal) |
| **2019-11-17** | 5,783,241 | 426,941 | **185,195** | **\$57.77M** | **40.83** | 4.80 | **Mega-sale peak (11.4% of 2-month GMV in 1 day)** |
| **2019-11-16** | 6,027,932 | 406,778 | 68,247 | \$23.44M | **35.76** | 8.36 | Mega-sale launch & purchase-logging recovery |
| **2019-11-15** | 5,737,111 | 483,305 | **0** | **\$0.00M** | **34.55** | **8.47** | **Critical Purchase-Tracking Outage (0 logged buys!)** |
| **2019-11-08** | 1,793,319 | 77,369 | 25,714 | \$7.74M | **31.40** | 3.10 | Sudden cart-tracking surge (+298% daily cart jump) |
| **2019-10-14** | 1,381,439 | 44,858 | 28,405 | \$9.36M | **21.15** | 1.61 | October mid-month promotional peak |
| **2019-11-14** | 2,877,130 | 170,472 | 22,124 | \$6.95M | **18.43** | 2.63 | Pre-sale traffic/cart ramp-up (+100% traffic) |

At the **session level** (`table18_session_anomalies.csv`, $n=50,000$ Nov sessions), Mahalanobis scoring ($\chi^2_{df=4, 0.999}$) flags **829 anomalous sessions (1.66%)** averaging **26.71 events** and **12.74 distinct products** (vs. `4.48` events and `2.85` products in normal sessions) with a **24.85% purchase rate** (4.8× normal)—distinguishing intensive bulk-reseller / power-shopper sessions from ordinary retail traffic.

---

## 6. Managerial Implications & E-Commerce Action Playbook

1. **Fix Catalog Metadata Without Dropping Revenue (\$52.81M Opportunity):** Nearly one-third of traffic and **\$52.81M in orders** sit in uncategorized SKUs (`category_code = NULL`). Automated taxonomy enrichment (using product titles/brand co-occurrence) can immediately unlock browse-navigation and recommendation revenue for 10.5% of store GMV.
2. **VIP Tier Protection & Reseller Separation (18.2% → 56.4% GMV):** Retaining the 126,949 `VIP / High-Frequency` buyers (and separating DBSCAN's 4% \$4,948-mean reseller tier into a dedicated B2B pricing channel) protects over half of store revenue while keeping retail promo budgets focused on converting the 32.9% `High-Ticket Focused` cohort.
3. **Real-Time Conversion Intervention (0.903 ROC-AUC):** Deploying `HistGradientBoosting` / `Random Forest` on live pre-purchase clicks identifies high-intent sessions (`F1 = 0.556`, `PR-AUC = 0.505`) for targeted free-shipping or micro-discount nudges—while the **Browse-Only (`0.781` AUC)** model enables early intervention even *before* cart addition.
4. **High-Lift Cross-Sell Merchandising Bundles:** Directly deploy checkout bundles for PC components (`cpu + motherboard`, Lift 84.9×), car audio (`subwoofer + player`, Lift 19.2×), built-in kitchens (`hood + hob + oven`, Lift 17.4–18.6×), and 14-day email retargeting for major appliances (`refrigerator → washer`, Lift 2.0×).
5. **Automated Multivariate Telemetry Alerting:** Deploying daily Mahalanobis $D^2 > \chi^2_{0.99}$ monitoring would have triggered an immediate Sev-1 alert on **November 15 (`D² = 34.55`, `0` purchases)**—preventing silent analytics blindness during peak promotional traffic.

---

## 7. Threats to Validity & Avoiding False Discoveries

Consistent with Tan et al. (2019), Table 6 summarizes our empirical validity audit (`table19_validity_safeguards.csv`):

| Validity Threat | Empirical Manifestation in REES46 | Implemented Mitigation |
| :--- | :--- | :--- |
| **1. Informative Missingness** | 32.21% missing `category_code` holds \$52.81M GMV | Explicit `'unknown'` category + missingness ratio features |
| **2. Chronological Sampling Bias** | First 100k rows underestimate cart rate by 44.3% | 100% DuckDB full audit + stratified reservoir sampling |
| **3. Target Leakage in Sessions** | Post-purchase clicks inflate naive session classifiers | SQL window truncation strictly at `event_ts < first_purchase_ts` |
| **4. Accuracy Paradox & Drift** | 94.4% Accuracy is trivial at 5.58% base rate; +227% Nov cart shift | Out-of-time Nov evaluation with PR-AUC/ROC-AUC/F1 & ablation |
| **5. Popularity & Scale Traps** | Smartphones = 66.3% GMV; raw Z-score flags 20.5% GMV as outliers | `Lift >= 1.20` FP-Growth filter; `log1p` + DBSCAN separation |

**Remaining Limitations:** (a) The dataset spans 61 pre-pandemic days (Oct–Nov 2019), so annual seasonality beyond Q4 is unobserved; (b) `remove_from_cart` events and user demographics are absent in the REES46 public schema; (c) November 15's zero-purchase tracking gap slightly depresses November total GMV and should be flagged in any downstream revenue forecasting.

---

## 8. Conclusion & Future Work

This study demonstrates that aligning classical and modern data mining methods (Tan et al., 2019) with **domain-appropriate analytical granularities** transforms 109.95 million noisy clickstream events into rigorous, leak-free predictive models and high-value commercial discoveries. Rather than applying algorithms blindly to raw event logs, our multi-granularity architecture exposes critical operational realities—including \$52.81M in uncategorized revenue, extreme smartphone and VIP concentration, severe behavioral multicollinearity, November's cart instrumentation shift, high-lift cross-sell bundles (up to 84.9×), and the November 15 checkout-tracking outage.

Future work should extend this reproducible baseline to: (1) sequence-aware session architectures (GRU4Rec / Transformers) leveraging exact intra-session click ordering; (2) causal uplift modeling to distinguish persuadable shoppers from organic converters; and (3) multi-month survival / BG-NBD customer lifetime value modeling across the full 7-month REES46 archive.

---

## References

1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education. (`https://www-users.cs.umn.edu/~kumar001/dmbook/index.php`).
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 Marketing Platform / Open CDP Project. Kaggle: `https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store`.
3. Roychowdhury, S., Alareqi, E., & Li, W. (2021). OPAM: Online Purchasing-behavior Analysis using Machine learning. *International Joint Conference on Neural Networks (IJCNN)*.
4. Hidasi, B., & Czapp, Á. T. (2023). The Effect of Third Party Implementations on Reproducibility in Session-Based Recommendation. *ACM RecSys / arXiv*.
5. Han, J., Pei, J., & Yin, Y. (2000). Mining Frequent Patterns without Candidate Generation (FP-Growth). *Proceedings of the ACM SIGMOD International Conference on Management of Data*, 1–12.
6. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise (DBSCAN). *Proceedings of KDD-96*, 226–231.
7. Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.
8. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
