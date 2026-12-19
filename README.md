# REES46 — Multi-Granularity Behavioral Data Mining Study (Oct–Nov 2019)

Complete, reproducible research project analyzing **100% of the October–November 2019 REES46 multi-category e-commerce clickstream dataset** (`109,950,743` events, `14.68 GB`, `\$505.15M` GMV), grounded in the methodological framework of *Tan, Steinbach, Karpatne, & Kumar (2019)*.

## Project Deliverables

1. **Master Modular Jupyter Notebook (79 cells — 32 Markdown + 47 Executed Code Cells):**
   - [REES46_Data_Mining_Complete_Study.ipynb](./REES46_Data_Mining_Complete_Study.ipynb)
2. **Academic Research Paper (English, IMRaD Structure):**
   - [paper/REES46_Research_Paper.md](./paper/REES46_Research_Paper.md)
3. **Arabic Companion Guides:**
   - [paper/Complete_Beginner_Guide_AR.md](./paper/Complete_Beginner_Guide_AR.md) — Step-by-step A-to-Z explanation of every concept, function, algorithm, and chart from scratch.
   - [paper/Methodology_Guide_AR.md](./paper/Methodology_Guide_AR.md) — Concise methodological rationale & defense Q&A.
4. **Verified Empirical Artifacts:**
   - `outputs/figures/`: 17 publication-resolution (300 DPI) PNG figures (`fig01`–`fig17`)
   - `outputs/tables/`: 19 verified CSV tables (`table01`–`table19`)

## Reproducibility & Quick Start

1. Keep the untouched original `2019-Oct.csv` and `2019-Nov.csv` files inside `data_raw/`.
2. Activate the isolated Python virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Open `REES46_Data_Mining_Complete_Study.ipynb` in VS Code or Jupyter, select kernel **`REES46 Data Mining (.venv)`**, and run cells top-to-bottom.

## Key References
- Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd Ed.). Pearson.
- Kechinov, M. (2019). *eCommerce behavior data from multi-category store* (REES46 Open CDP / Kaggle).
