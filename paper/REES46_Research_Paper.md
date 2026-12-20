# REES46 E-Commerce Clickstream Data Mining Study (Oct–Nov 2019)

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
| **Scale** | **109,950,743** events \| ~14.68 GB raw CSV \| **23.02M** sessions \| **61 days** |
| **Executable Study** | [REES46_Data_Mining_Complete_Study.ipynb](../REES46_Data_Mining_Complete_Study.ipynb) (55 cells: 14 MD + 41 short Code cells; 100% executed with zero warnings) |
| **Figures** | 7 charts saved directly by the notebook (`outputs/figures/fig01`–`fig07`) |

---

## Abstract

We conduct an empirical, leakage-free data mining study across **109,950,743 clickstream events** from the October–November 2019 REES46 e-commerce dataset using a single self-contained, lab-style Jupyter Notebook backed by DuckDB Parquet caching (`oct.parquet` and `nov.parquet`). Each analytical stage is aligned to its natural unit of analysis (`Event`, `Category`, `Session`, `Customer`, or `Day`), benchmarked against explicit simple baselines (`DummyRegressor`, `DummyClassifier`), and reported with strict terminological discipline.

Key verified findings: **(1)** Retaining missing `category_code` values (`32.34%`) as `'unknown'` preserves **407,643 purchase events worth \$52.81M (`10.45%` of total recorded purchase-event value)**, while keeping `256,761` `price <= 0` `view`/`cart` events preserves unbiased behavioral counts. **(2)** Unbiased spend regression across **all 347,118 October buyers** (including the `73.7%` with `\$0` in November) beats both baselines on squared log error (`RMSE(log1p): 2.6944 [Train Mean] / 3.1099 [Train Median] → 2.5139`, `R²(log1p) = 0.1295`), whereas back-transformed `expm1` predictions (shifted conditional geometric mean) improve raw dollar MAE by only `\$1.73` (`0.64%`) over the train-only Median baseline (`\$271.03 → \$269.30`); on `277.7k` training rows, `OLS`, `RidgeCV`, and `LassoCV` converge despite severe multicollinearity (`VIF = 346.98`). **(3)** Early-session classification over an identical **first-3-non-purchase-events** window (excluding `3,821` month-boundary sessions and any purchase at `<= ts3`, tested out-of-time on `100k` November sessions at a `7.11%` buy rate) achieves **`Nov ROC-AUC = 0.7166`** and **`PR-AUC = 0.2378`** (`3.34×` baseline `0.0711`, `F1 = 0.3326`) with **Random Forest**, closely matched on F1 by **Logistic Regression** (`ROC = 0.7102`, `F1 = 0.3341`) and **Decision Tree (`d=8`)** (`ROC = 0.7116`, `F1 = 0.3332`). **(4)** Lift-filtered **FP-Growth** (`Lift >= 1.20`) on **`29,414` multi-category purchase sessions** (**`2.10%`** of all `1,402,758` purchasing sessions) uncovers genuine in-session complements (`cpu ↔ motherboard` Lift `84.93`, `subwoofer ↔ auto player` Lift `19.16`, `hood / hob / oven` Lift `17.35–18.58`). **(5)** **K-Means (`k=4`)** across all **697,470 buyers** (after `log1p` and `StandardScaler`) shows `C4: Very High Value / Repeat` (`14.35%` of buyers) accounts for **`57.63%`** of recorded purchase-event value (`mean = \$2,909.43`), visualized approximately via 2D **PCA** (`71.4%` variance). **(6)** Parametric **Mahalanobis $D^2$** ($\chi^2_{df=5, 0.99} = 15.09$) and nonparametric **$k$-NN ($k=4$)** agree strongly (**Spearman $\rho = 0.764$**) and flag **7 days**, led by `Nov 15–18` (`2019-11-15` zero logged purchases despite `5.74M` views & `483K` carts; `2019-11-17` `\$57.77M` peak; `Nov 18` lag-1 drop) for engineering and business review.

---

## 1. Method Selection & Excluded Techniques

| Stage | Unit of Analysis | Methods Applied | Excluded & Why |
| :--- | :--- | :--- | :--- |
| **Reading & EDA** | Event / Category / Buyer | DuckDB Parquet cache, `200k` sample, `describe`, `hist`, `boxplot`, `corr` | Numeric stats on nominal IDs (`user_id`, `product_id`, `category_id`) |
| **Quality & Preprocessing** | Event / Buyer / Time Period | `'unknown'` encoding, price-only `price > 0`, `log1p`, Temporal Aggregation, Sampling check | `dropna()` (loses \$52.81M); raw `|Z|>3` deletion (loses 20.54%); standalone `Discretization` (unused by models) |
| **Regression** | Customer (All `347,118` Oct buyers) | `DummyRegressor`, `OLS`, `VIF`, `RidgeCV`, `LassoCV` | Filtering to future Nov repeat buyers (selection bias); artificial small-sample sub-slicing |
| **Classification** | Session (First 3 non-purchase events) | `crosstab`, `DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest` | Asymmetric truncation windows (leakage); $O(N^2)$ RBF-SVM & redundant classifiers |
| **Association** | Multi-Category Purchase Session (`29,414`) | `FP-Growth` (`Lift >= 1.20`) | `Apriori` (memory cost); raw `Confidence` (smartphone bias) |
| **Clustering** | Customer (`697,470` buyers) | `StandardScaler`, `K-Means` (`k=4`), 2D `PCA` (visual only) | `Hierarchical`/`Spectral` ($O(N^2)$); `DBSCAN` (redundant outlier check) |
| **Anomaly Detection** | Day (`61` days) | `Mahalanobis D²` ($\chi^2$) + `k-NN` (`k=4`) on `log1p` diffs | Raw `pct_change()` (breaks on `2019-11-15` zero purchases) |

---

## 2. Verified Empirical Results

### 2.1 Exploration & Data Quality
- **Population Audit:** `42,448,764` events (`\$229.96M` purchase-event value) in October vs. `67,501,979` events (`\$275.19M` purchase-event value) in November; `view → cart` jumped from `2.27%` to `4.77%`, while `view → purchase` shifted from `1.82%` to `1.44%`. `electronics.smartphone` leads known categories (`\$334.87M`).
- **Quality Checks:** Missing `category_code` (`32.34%` sample) holds `407,643` purchase events (`\$52.81M` = `10.45%`) → retained as `'unknown'`. Non-positive prices (`256,761` rows: `252,203` views + `4,558` carts, `0` purchases) are excluded **only** from price calculations, not from event counts. Raw buyer `|Z|>3` (`0.96%` of buyers) holds `20.54%` of purchase-event value → stabilized via `log1p` (`skew: 33.98 → 0.13`). Weekly aggregation cuts CV `-72.5%` (`1.327 → 0.365`). First-100k chronological slicing underestimates October cart rate (`1.21%` vs. `2.18%`).

### 2.2 Unbiased Spend Regression (All `347,118` October Buyers; `26.30%` Repeat in Nov)

| Model | Best $\alpha$ | Test RMSE (`log1p USD`) | Test MAE (`log1p USD`) | Test MAE (`USD`) | Test $R^2$ (`log1p`) | $\sum|\beta_j|$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`Train Mean`)** | — | 2.6944 | 2.2769 | \$272.75 | 0.0000 | — |
| **Baseline (`Train Median = $0`)** | — | 3.1099 | **1.5531** | \$271.03 | -0.3323 | — |
| **OLS (Full Train `277.7k`)** | — | **2.5139** | 2.0240 | **\$269.30** | **0.1295** | 5.793 |
| **RidgeCV (Full Train `277.7k`)** | 5.6234 | **2.5139** | 2.0240 | \$269.31 | **0.1295** | 5.752 |
| **LassoCV (Full Train `277.7k`)** | 0.0001 | 2.5140 | 2.0241 | \$269.36 | 0.1294 | 5.603 |

*(Under `log1p`, OLS estimates $E[\log(1+y)\mid X]$; back-transforming via $\exp(\hat{y}_{\log})-1$ yields the shifted conditional geometric mean—neither the conditional mean nor exact median under `73.7%` zeros—explaining why raw dollar MAE improves by only `\$1.73` over `Train Median`. Train/test users are 100% disjoint within the single available Oct→Nov period.)*

### 2.3 Symmetric Early-Session Classification (Oct Train/Val → Nov Out-of-Time Test, `7.11%` Buy)

| Model | Oct-Val ROC | **Nov-Test ROC** | **Nov-Test PR** | **Nov-Test F1** | Precision | Recall | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`DummyClassifier`)** | 0.5000 | 0.5000 | 0.0711 | 0.0000 | 0.0000 | 0.0000 | 0.9289 |
| **Logistic Regression** | 0.6967 | 0.7102 | 0.2071 | **0.3341** | 0.2767 | 0.4213 | 0.8806 |
| **Decision Tree (Entropy, `d=8`)** | 0.6909 | 0.7116 | 0.2221 | 0.3332 | **0.2834** | 0.4043 | 0.8849 |
| **Random Forest (150 Trees, `d=12`)** | **0.7004** | **0.7166** | **0.2378** | 0.3326 | 0.2728 | **0.4261** | 0.8784 |

*(All `3,821` Oct→Nov boundary-crossing sessions and any session with a purchase at `<= ts3` are excluded so same-second non-purchase ties in `~0.22%` of eligible sessions never affect target definition; early cart within clicks `1..3` raises later-session buy rate from `5.74%` to `38.61%`.)*

### 2.4 Association Rules, Buyer Clustering & Daily Anomaly Detection
- **Association (`FP-Growth`, `Lift >= 1.20`):** Scoped strictly to `29,414` multi-category known-taxonomy sessions (**`2.10%`** of all `1,402,758` purchasing sessions): `cpu ↔ motherboard` (`Lift = 84.93`, Conf `65.3%`), `subwoofer ↔ auto.accessories.player` (`Lift = 19.16`), `hood ↔ hob` (`Lift = 18.58`), `hob → oven` (`Lift = 17.35`), `ironing_board → iron` (`Lift = 12.60`).
- **K-Means (`k=4`, All `697,470` Buyers):** `Silhouette` peaks at `k=2` (`0.257`), while `k=4` (`0.212`, SSE elbow) separates 4 behavioral profiles: `C1: Low Value` (`20.87%` buyers → `2.06%` value), `C2: Mid Value / High Browse` (`27.09%` → `10.28%`, `121.53` mean views), `C3: High Value / Low Browse` (`37.70%` → `30.03%`, `12.73` mean views), and `C4: Very High Value / Repeat` (**`14.35%` → `57.63%` value**, `mean = \$2,909.43`, `freq = 7.74`). 2D PCA (`71.4%` variance) provides visual projection only.
- **Anomaly Detection (`61` Days):** `Mahalanobis D²` ($\chi^2_{0.99} = 15.09$) and `k-NN (k=4)` correlate strongly (**Spearman $\rho = 0.764$**) and flag **7 days**, led by `2019-11-18` ($D^2 = 45.01$, lag-1 rebound), `2019-11-17` ($D^2 = 40.83$, `\$57.77M` peak), `2019-11-16` ($D^2 = 35.76$), and `2019-11-15` ($D^2 = 34.55$, `#1 in k-NN = 8.474`, `0` logged purchases). Parametric $\chi^2$ thresholds assume multivariate normality and independence of daily diffs; flagged days require engineering verification rather than assuming outage or fraud.

---

## 3. Limitations & References
- **Limitations:** REES46 contains no returns, cancellations, taxes, payment confirmations, or `remove_from_cart` events. Therefore, purchase-event price totals are not confirmed net revenue, sessions do not equal guaranteed single invoices, and statistical anomalies are diagnostic alerts rather than confirmed technical failures or fraud.
- **References:**
  1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
  2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / Kaggle.
