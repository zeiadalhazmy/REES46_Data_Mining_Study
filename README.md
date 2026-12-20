# REES46 E-Commerce Clickstream Data Mining Study (Oct–Nov 2019)

A simple, reproducible, lab-style data mining study on the **REES46 Multi-Category E-Commerce Behavior Logs** (`2019-Oct.csv` & `2019-Nov.csv`, **109,950,743 events**, ~14.68 GB CSV, 61 days).

The entire workflow runs sequentially inside a single self-contained Jupyter Notebook ([`REES46_Data_Mining_Complete_Study.ipynb`](./REES46_Data_Mining_Complete_Study.ipynb)) with **41 short, single-purpose code cells**, zero external ETL scripts, zero data leakage, and zero selection bias.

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

## Summary of Verified Results

| Section | Unit of Analysis | Methods Applied | Key Verified Result |
| :--- | :--- | :--- | :--- |
| **1–3. Reading, Tabular Ops & EDA** | Event / Category / Buyer | DuckDB Parquet cache (`oct.parquet`, `nov.parquet`), `200k` reservoir sample, `describe`, `hist`, `boxplot`, `corr` | `42.45M` Oct & `67.50M` Nov events (`23.02M` sessions); `electronics.smartphone` leads recorded purchase-event value (`$334.87M`). |
| **4. Data Quality & Preprocessing** | Event / Buyer / Time Period | `'unknown'` missing encoding, price-only `price > 0`, Z-score vs `log1p`, Hourly/Daily/Weekly aggregation, Sampling check | Retains `$52.81M` (`10.45%`) purchase-event value in missing `category_code`; preserves all `256,761` `price <= 0` view/cart events for behavioral counts; `log1p` cuts buyer skew `33.98 → 0.13`; weekly aggregation cuts CV `-72.5%` (`1.327 → 0.365`); first-100k slice underestimates Oct cart rate (`1.21%` vs `2.18%`). |
| **5. Regression** | Customer (All `347,118` Oct buyers) | `DummyRegressor` (`mean` & `median`), `OLS`, `VIF`, `RidgeCV`, `LassoCV` | Unbiased forecast (including `73.7%` with `$0` in Nov): `OLS/RidgeCV/LassoCV` reach **`RMSE(log1p) = 2.5139`**, **`R²(log1p) = 0.1295`** vs. `Train Mean` (`2.6944`, `0.0000`) & `Train Median` (`3.1099`, `-0.3323`); back-transformed **`MAE(USD)`** improves by only `$1.73` (`0.64%`) over `Train Median` (`$271.03 → $269.30`). Under `VIF = 346.98`, linear models converge on `277.7k` rows. |
| **6. Classification** | Session (First 3 non-purchase events; boundary & `<= ts3` purchases excluded) | `crosstab`, `DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest` (Oct → Nov) | Symmetric window (`7.11%` Nov buy rate): **`Random Forest`** leads ranking (**`Nov ROC-AUC = 0.7166`**, **`PR-AUC = 0.2378`** = `3.34×` baseline `0.0711`, `F1 = 0.3326`), with `Decision Tree (d=8)` (`0.7116`, `F1 = 0.3332`) and `Logistic Regression` (`0.7102`, `F1 = 0.3341`) close. Early cart lifts buy rate `5.74% → 38.61%`. |
| **7. Association Analysis** | Multi-Category Purchase Session (`29,414` = `2.10%` of `1.40M` buy sessions) | `FP-Growth` (`Lift >= 1.20`) | Applies only to multi-category known-taxonomy sessions: `cpu ↔ motherboard` (**Lift `84.93`**, Conf `65.3%`), `subwoofer ↔ auto.accessories.player` (**Lift `19.16`**), `hood / hob / oven` (**Lift `17.35–18.58`**). |
| **8. Cluster Analysis** | Customer (`697,470` buyers) | `StandardScaler` + `K-Means` (`k=4`, Elbow) + 2D `PCA` (visual only) | `C4: Very High Value / Repeat` (`14.35%` of buyers, `mean freq = 7.74`) represents **`57.63%`** of recorded purchase-event value; `C2` (`121.53` views) vs `C3` (`12.73` views) separate browsing intensity; 2D PCA retains `71.4%` variance for plotting only. |
| **9. Anomaly Detection** | Day (`61` days) | `Mahalanobis D²` ($\chi^2_{0.99}$) + `k-NN` (`k=4`) on daily `log1p` diffs | **Spearman $\rho = 0.764$**; flags **`7`** days above `15.09`, led by `Nov 15–18` (`2019-11-15`: `0` logged purchases despite `5.74M` views & `483K` carts; `2019-11-17`: `$57.77M` peak; `Nov 18`: lag-1 post-peak drop) for engineering verification. |

---

## Visual Outputs

![Classification Curves](outputs/figures/fig05_classification_curves.png)

![K-Means Clusters and 2D PCA](outputs/figures/fig06_kmeans_clusters.png)

![Daily Multivariate Anomalies](outputs/figures/fig07_daily_anomalies.png)

---

## Repository Structure

```text
REES46_Data_Mining_Study/
├── REES46_Data_Mining_Complete_Study.ipynb   # Primary self-contained notebook (41 code cells)
├── archive/                                  # Preserved copy of the previous notebook version
├── paper/                                    # Concise aligned English report & Arabic study guide
├── outputs/figures/                          # 7 figures generated directly by the notebook
├── data_raw/                                 # Place untouched 2019-Oct.csv & 2019-Nov.csv here
├── requirements.txt
└── README.md
```

## How to Run

```powershell
# 1. Place untouched 2019-Oct.csv and 2019-Nov.csv in data_raw/
# 2. Install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Open and run REES46_Data_Mining_Complete_Study.ipynb from top to bottom
```

> **Note:** On the first run, Section 1 creates compact ZSTD Parquet copies (`data_processed/oct.parquet` and `nov.parquet`) directly from `data_raw/` (~82s once); subsequent runs reuse them automatically (~3.3 min full execution).

## References
1. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson Education.
2. Kechinov, M. (2019). *eCommerce behavior data from multi-category store* [Dataset]. REES46 / [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store).
