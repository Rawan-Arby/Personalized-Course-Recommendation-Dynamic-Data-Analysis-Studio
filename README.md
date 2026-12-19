# Personalized Course Recommendation & Dynamic Data Analysis Studio

A complete, modular, and **dataset-independent** Data Mining & Machine Learning project built for **Project 2: Personalized Course Recommendation Application** on the **Canvas Network Person-Course** dataset (`CNPC_1401-1509_DI_v1_1_2016-03-01.csv`).

The repository combines three Jupyter Notebooks (deep analysis on the Canvas Network dataset) with a unified **8-page Streamlit web application** that works dynamically on **any CSV or Excel dataset** with zero hardcoded column names.

---

## Project Architecture

```text
course-rec-project/
├── app.py                        # Main Streamlit entry point (connects all 8 pages)
├── requirements.txt              # Unified Python dependencies
├── README.md                     # Project overview, setup, and usage guide
├── data/
│   ├── CNPC_1401-1509_DI_v1_1_2016-03-01.csv
│   └── CNPC_cleaned.csv          # Cleaned dataset (325,052 rows × 26 columns)
├── engines/                      # Reusable analysis engines (no Streamlit UI code)
│   ├── data_quality_engine.py    # Quality audit (0-100), cleaning ops & exports
│   ├── eda_module.py             # Automated EDA & MOOC diagnostics
│   ├── preprocessing_engine.py   # Leak-free preprocessing & feature engineering
│   └── recsys_engine.py          # Apriori, FP-Growth, CF, SVD & Hybrid RecSys
├── views/                        # Streamlit view modules (named views/ to avoid duplicate nav)
│   ├── eda_preprocess.py         # Tabbed EDA, Preprocessing & Export view
│   ├── recsys_page.py            # Interactive Recommendation System view
│   └── ml_models.py              # Dynamic Classification / Regression / Clustering view
├── notebooks/
│   ├── 01_CNPC_Data_Understanding_Cleaning_EDA-v2.ipynb
│   ├── 02_EDA_Preprocessing_RecSys.ipynb
│   └── 03_ML_Ensemble_Analysis.ipynb
├── reports/
│   ├── CNPC_Data_Quality_Report.html
│   └── CNPC_Data_Quality_Report_Cleaned.html
└── models/                       # Saved trained ML pipelines (.joblib)
```

> **Note:** Streamlit view modules are stored inside `views/` instead of `pages/` so Streamlit does not generate a duplicate sidebar navigation menu above `st.radio`.

---

## Key Features (Streamlit Web App)

1. **Dashboard** — Dataset KPIs, overall Data Quality Score (0–100), column-type breakdown, missing-value chart, and before/after cleaning progress.
2. **Data Explorer** — Head/Tail/Random sample preview, quick row filtering, schema & cardinality table, descriptive statistics, and value-count inspector.
3. **Data Cleaning** — Disguised missing token conversion, exact & smart key deduplication, column dropping, dtype conversion, imputation (`mean`, `median`, `mode`, `constant`, `KNN`, `drop_rows`), text standardization, outlier handling (`IQR` / `log1p`), audit log, and CSV/Excel/JSON export.
4. **Visualization** — Interactive Plotly **Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot, Line Chart, Correlation Heatmap (Pearson/Spearman), and Count Plot** with HTML export.
5. **Data Quality Report (Bonus)** — Automatic per-column diagnostics, hidden missing values, IQR vs. Z-Score outlier comparison, and downloadable standalone HTML report.
6. **EDA & Preprocessing** — Summary statistics (mean, median, mode, std, min, max), correlation heatmap, categorical frequencies, dynamic group-by/aggregation, configurable feature dropping, Label/One-Hot Encoding, StandardScaler/MinMaxScaler, and CSV/Excel/TXT export.
7. **Course Recommendations** — Dynamic User/Item selection for **Apriori vs. FP-Growth** Association Rule Mining, **Popularity / Item-Based CF / User-Based CF / SVD / Hybrid** recommenders, and Leave-One-Out evaluation (`HitRate@K`, `Precision@K`, `Recall@K`, `NDCG@K`, `MRR@K`, `Coverage@K`).
8. **Machine Learning & Ensemble** — Dynamic **Classification, Regression & Clustering**, individual vs. ensemble model comparison (**Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, AdaBoost, Gradient Boosting**), evaluation metrics & confusion matrix, live prediction form, and downloadable results (`.csv`) and trained model pipeline (`.joblib`).

---

## Dataset Summary (`CNPC_cleaned.csv`)

* **Records:** `325,052` rows × `26` columns
* **Learners:** `224,914` unique users (`41,229` users enrolled in `≥ 2` courses — `18.33%`)
* **Courses:** `238` unique courses (`99.39%` user–course interaction matrix sparsity)
* **Target Column Note:** Neither the raw nor cleaned Canvas Network dataset contains a `certified` column. For supervised ML notebooks:
  * **Classification targets:** `explored` (imbalanced binary), `viewed` (binary), or `grade_reqs` / derived `grade >= 0.5` (with `grade`, `completed_%`, and `grade_reqs` dropped to prevent data leakage).
  * **Regression target:** `grade` on non-null rows (`81,879` records).

---

## Team Division

| Role | Responsibility | Core Deliverables |
| :--- | :--- | :--- |
| **Member 1** | Data Engineer & Visualization | `01_CNPC_Data_Understanding_Cleaning_EDA-v2.ipynb`, `engines/data_quality_engine.py`, `CNPC_cleaned.csv`, HTML Data Quality Reports, Core Streamlit pages 1–5 |
| **Member 2** | EDA, Preprocessing & RecSys | `02_EDA_Preprocessing_RecSys.ipynb`, `engines/eda_module.py`, `engines/preprocessing_engine.py`, `engines/recsys_engine.py`, `views/eda_preprocess.py`, `views/recsys_page.py` |
| **Member 3** | ML, Ensemble & Integration | `03_ML_Ensemble_Analysis.ipynb`, `views/ml_models.py`, unified `app.py`, `requirements.txt`, `README.md`, testing with new data, report & slides coordination |

---

## Installation & Quick Start

1. **Clone the repository and enter the folder:**
   ```bash
   git clone <your-repo-url>
   cd course-rec-project
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
   Upload any **CSV** or **Excel (`.xlsx` / `.xls`)** file from the sidebar — or click **Load Project Data (`CNPC_cleaned.csv`)** if `data/CNPC_cleaned.csv` is present locally.

5. **Run the Jupyter Notebooks (in order):**
   ```bash
   jupyter notebook
   ```
   Open and execute:
   1. `notebooks/01_CNPC_Data_Understanding_Cleaning_EDA-v2.ipynb`
   2. `notebooks/02_EDA_Preprocessing_RecSys.ipynb`
   3. `notebooks/03_ML_Ensemble_Analysis.ipynb`

---

## Testing Dataset Independence (New Data)

To verify that the application works dynamically without code changes:
1. Run `streamlit run app.py`.
2. Upload any unrelated tabular **CSV** or **Excel** dataset via the sidebar.
3. Walk through **Dashboard → Data Explorer → Data Cleaning → Visualization → EDA & Preprocessing → Machine Learning & Ensemble** (and **Course Recommendations** if the dataset has User and Item ID columns).
4. Confirm all metrics, charts, preprocessing transforms, and model outputs adapt automatically with no errors or lingering session state from the previous dataset.
