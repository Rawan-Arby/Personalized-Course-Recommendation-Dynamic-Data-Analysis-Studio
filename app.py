"""
app.py — Unified Dynamic Data Analysis, Recommendation & ML Studio
Project 2: Personalized Course Recommendation Application

Integrates all 3 team members' Streamlit modules under a single
dataset-independent interface (zero hardcoded column names):
  Member 1 — Data Engineer & Visualization:
    1. Dashboard (KPIs & Overview)
    2. Data Explorer (Preview/Filter, Dtypes, Stats, Value Counts)
    3. Data Cleaning (Interactive Operations + Audit Log + Exports)
    4. Visualization (8 Interactive Plotly Charts + HTML Export)
    5. Data Quality Report (Automatic 0-100 Score + Standalone HTML Report)
  Member 2 — EDA, Preprocessing & Recommendation Systems:
    6. EDA & Preprocessing (Stats, Correlation, Group-By, Encoding/Scaling, Export)
    7. Course Recommendations (Apriori/FP-Growth, Collaborative Filtering, SVD, Hybrid)
  Member 3 — Machine Learning, Ensemble & Integration:
    8. Machine Learning & Ensemble (Classification, Regression, Clustering, Prediction, Export)

Supports ANY CSV or Excel (.xlsx / .xls) dataset with dynamic column detection.
Note: View modules live in `views/` (not `pages/`) to prevent duplicate Streamlit auto-navigation.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure project root is on sys.path regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from engines import data_quality_engine as dqe
except ImportError as exc:
    st.error(
        "Missing core engine: `engines/data_quality_engine.py`. "
        "Please place Member 1's `data_quality_engine.py` inside the `engines/` folder."
    )
    st.stop()


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Personalized Course Recommendation & Dynamic Data Studio",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# Session State Initialization
# -----------------------------
DOWNSTREAM_STATE_KEYS = (
    "df_processed",
    "ml_results",
    "trained_pipes",
    "best_model_name",
    "feature_cols",
    "num_cols",
    "cat_cols",
    "X_test",
    "y_test",
    "problem_type",
    "recsys_rules",
    "recsys_freq_items",
    "recsys_benchmark",
    "recsys_cmp_arm",
    "recsys_model",
)

for key, default in {
    "raw_df": None,
    "df": None,
    "dataset_name": None,
    "cleaning_log": [],
    "file_sig": None,
    "last_uploaded_sig": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def clear_downstream_state() -> None:
    """Clear cached preprocessing, RecSys, and ML outputs when dataset changes/resets."""
    for key in DOWNSTREAM_STATE_KEYS:
        if key in st.session_state:
            del st.session_state[key]


def record_step(new_df: pd.DataFrame, message: str) -> None:
    """Update active dataframe and append cleaning operation to audit log."""
    st.session_state.df = new_df
    st.session_state.cleaning_log.append(message)
    clear_downstream_state()
    st.success(message)


def find_local_cnpc() -> Optional[Path]:
    """Locate CNPC_cleaned.csv if present locally for quick demo loading."""
    candidates = [
        ROOT_DIR / "data" / "CNPC_cleaned.csv",
        ROOT_DIR / "CNPC_cleaned.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_local_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str, low_memory=False)


def render_view_module(module_name: str, expected_path: str) -> None:
    """Import and invoke `render()` from a module inside `views/` safely."""
    try:
        mod = importlib.import_module(f"views.{module_name}")
    except ImportError as exc:
        st.warning(
            f"View module `{expected_path}` is not available yet (or a dependency is missing).\n\n"
            f"Details: `{exc}`"
        )
        return

    if not hasattr(mod, "render"):
        st.error(f"Module `{expected_path}` must expose a `render()` function.")
        return

    mod.render()


# -----------------------------
# Navigation Pages Definition
# -----------------------------
NAV_PAGES = [
    "🏠 Dashboard",
    "🔍 Data Explorer",
    "🧹 Data Cleaning",
    "📈 Visualization",
    "📋 Data Quality Report",
    "🧪 EDA & Preprocessing",
    "🎯 Course Recommendations",
    "🤖 Machine Learning & Ensemble",
]


# -----------------------------
# Sidebar: Dynamic Upload & Navigation
# -----------------------------
with st.sidebar:
    st.title("🎓 Dynamic Data Studio")
    st.caption("Project 2: Course RecSys, Data Mining & ML")

    uploaded = st.file_uploader(
        "Upload CSV or Excel Dataset",
        type=["csv", "xlsx", "xls"],
        help="Works dynamically with ANY tabular dataset (zero hardcoded column names).",
    )

    if uploaded is not None:
        sheet_choice = None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            sheets = dqe.get_excel_sheets(uploaded)
            sheet_choice = st.selectbox("Select Excel Sheet", sheets)
        sig = f"upload:{uploaded.name}:{uploaded.size}:{sheet_choice}"
        if st.session_state.last_uploaded_sig != sig:
            with st.spinner("Loading uploaded dataset..."):
                loaded_df = dqe.load_dataset(uploaded, uploaded.name, sheet_name=sheet_choice)
                st.session_state.raw_df = loaded_df.copy()
                st.session_state.df = loaded_df.copy()
                st.session_state.dataset_name = (
                    uploaded.name if not sheet_choice else f"{uploaded.name} [{sheet_choice}]"
                )
                st.session_state.cleaning_log = []
                st.session_state.file_sig = sig
                st.session_state.last_uploaded_sig = sig
                clear_downstream_state()

    # Optional quick-load button for the cleaned Canvas Network dataset
    local_cnpc = find_local_cnpc()
    if local_cnpc is not None:
        if st.button("⚡ Load Project Data (CNPC_cleaned.csv)", use_container_width=True):
            with st.spinner("Loading CNPC_cleaned.csv..."):
                loaded_df = load_local_csv(str(local_cnpc))
                st.session_state.raw_df = loaded_df.copy()
                st.session_state.df = loaded_df.copy()
                st.session_state.dataset_name = local_cnpc.name
                st.session_state.cleaning_log = []
                st.session_state.file_sig = f"local:{local_cnpc.name}:{local_cnpc.stat().st_size}"
                clear_downstream_state()
                st.rerun()

    st.divider()
    page = st.radio("Navigation", NAV_PAGES)

    if st.session_state.df is not None:
        st.divider()
        st.markdown(f"**Active Dataset:** `{st.session_state.dataset_name}`")
        st.write(f"Rows: **{len(st.session_state.df):,}** | Cols: **{st.session_state.df.shape[1]}**")
        st.write(f"Cleaning Steps Applied: **{len(st.session_state.cleaning_log)}**")
        if st.button("↩️ Reset to Raw Dataset", use_container_width=True):
            st.session_state.df = st.session_state.raw_df.copy()
            st.session_state.cleaning_log = []
            clear_downstream_state()
            st.rerun()


# -----------------------------
# Empty State Guard
# -----------------------------
if st.session_state.df is None:
    st.title("Personalized Course Recommendation & Dynamic Data Studio")
    st.info("👈 Upload any **CSV** or **Excel (.xlsx / .xls)** dataset from the sidebar (or load `CNPC_cleaned.csv` if available locally) to begin.")
    st.markdown(
        """
        ### Integrated Modules (100% Dynamic & Dataset-Independent)
        **Member 1 — Data Engineering & Visualization**
        - **Dashboard:** KPIs, Quality Score (0–100), column-type breakdown, and missing-data snapshot.
        - **Data Explorer:** Head / Tail / Random sample, search & filter, schema/dtypes, descriptive stats, and value counts.
        - **Data Cleaning:** Hidden missing tokens, exact/smart deduplication, column dropping, text standardization, dtype conversion, outlier handling (`IQR` / `log1p`), imputation (`Mean`, `Median`, `Mode`, `Constant`, `KNN`), audit log, and CSV/Excel/JSON exports.
        - **Visualization:** Interactive Plotly **Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot, Line Chart, Correlation Heatmap, and Count Plot** with HTML export.
        - **Data Quality Report:** Automatic diagnostics + downloadable standalone HTML quality report.

        **Member 2 — EDA, Preprocessing & Recommendation Systems**
        - **EDA & Preprocessing:** Descriptive statistics, correlation heatmap, categorical distributions, dynamic group-by/aggregation, configurable Encoding & Scaling, and CSV/Excel/TXT exports.
        - **Course Recommendations:** Dynamic User/Item selection, **Apriori vs. FP-Growth** Association Rule Mining, **Item-Based CF / User-Based CF / SVD / Hybrid** recommenders, and **Leave-One-Out** evaluation.

        **Member 3 — Machine Learning, Ensemble & Integration**
        - **Machine Learning & Ensemble:** Dynamic **Classification, Regression & Clustering**, individual vs. ensemble comparison (**Random Forest, AdaBoost, Gradient Boosting**), evaluation plots, live prediction, and `.joblib` / CSV export.
        """
    )
    st.stop()


df: pd.DataFrame = st.session_state.df
col_types = dqe.infer_column_types(df)


# =========================================================
# PAGE 1: DASHBOARD (Member 1)
# =========================================================
if page == "🏠 Dashboard":
    st.title("🏠 Executive Dashboard")
    st.caption(f"Live overview of **{st.session_state.dataset_name}**")

    with st.spinner("Computing KPIs..."):
        audit = dqe.generate_quality_audit(df)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Rows", f"{audit['n_rows']:,}")
    k2.metric("Columns", f"{audit['n_cols']}")
    k3.metric("Missing (NaN)", f"{audit['null_pct']}%")
    k4.metric("Hidden Missing", f"{audit['hidden_cells']:,}")
    k5.metric("Exact Duplicates", f"{audit['duplicate_rows']:,}")
    k6.metric("Quality Score", f"{audit['overall_score']}/100", audit["grade_label"])

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Column Type Breakdown")
        type_df = pd.DataFrame(
            {
                "Type": ["Numeric", "Categorical/Text", "Datetime", "Boolean", "Constant/Empty"],
                "Count": [
                    len(col_types["numeric"]),
                    len(col_types["categorical"]),
                    len(col_types["datetime"]),
                    len(col_types["boolean"]),
                    len(col_types["constant"]),
                ],
            }
        )
        fig_t = px.pie(type_df[type_df["Count"] > 0], names="Type", values="Count", hole=0.45)
        st.plotly_chart(fig_t, use_container_width=True)

    with c_right:
        st.subheader("Top Columns by Missing (%)")
        miss_df = audit["column_summary"].head(15)
        if (miss_df["missing_pct"] > 0).any():
            fig_m = px.bar(
                miss_df[miss_df["missing_pct"] > 0].sort_values("missing_pct"),
                x="missing_pct",
                y="column",
                orientation="h",
                labels={"missing_pct": "Missing (%)", "column": "Column"},
                color="missing_pct",
                color_continuous_scale="OrRd",
            )
            st.plotly_chart(fig_m, use_container_width=True)
        else:
            st.success("Zero explicit NaN values in the active dataset!")

    st.subheader("Top Actionable Findings")
    for rec in audit["recommendations"]:
        st.markdown(f"- {rec}")

    if st.session_state.cleaning_log:
        st.subheader("Cleaning Progress (Raw → Current)")
        raw_r, raw_c = st.session_state.raw_df.shape
        raw_dup = int(st.session_state.raw_df.duplicated().sum())
        d1, d2, d3 = st.columns(3)
        d1.metric("Rows Δ", f"{len(df):,}", f"{len(df) - raw_r:,}")
        d2.metric("Columns Δ", f"{df.shape[1]}", f"{df.shape[1] - raw_c}")
        d3.metric("Duplicates Δ", f"{audit['duplicate_rows']:,}", f"{audit['duplicate_rows'] - raw_dup:,}")


# =========================================================
# PAGE 2: DATA EXPLORER (Member 1)
# =========================================================
elif page == "🔍 Data Explorer":
    st.title("🔍 Data Explorer")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Preview & Filter", "Schema & Dtypes", "Descriptive Stats", "Column Inspector"]
    )

    with tab1:
        mode = st.radio("View Mode", ["Head (First Rows)", "Tail (Last Rows)", "Random Sample"], horizontal=True)
        n_show = st.slider("Number of rows to preview", 5, 100, 15)
        selected_cols = st.multiselect("Columns to display", df.columns.tolist(), default=df.columns.tolist()[:12])
        preview_src = df[selected_cols] if selected_cols else df

        with st.expander("Optional Quick Row Filter"):
            f_col = st.selectbox("Filter by column", ["(None)"] + df.columns.tolist())
            if f_col != "(None)":
                if pd.api.types.is_numeric_dtype(df[f_col]) and df[f_col].notna().any():
                    mn, mx = float(df[f_col].min()), float(df[f_col].max())
                    if mn < mx:
                        lo, hi = st.slider(f"Range for {f_col}", mn, mx, (mn, mx))
                        preview_src = preview_src[(df[f_col] >= lo) & (df[f_col] <= hi)]
                else:
                    uniq_vals = df[f_col].dropna().astype(str).unique().tolist()[:100]
                    chosen = st.multiselect(f"Keep values in {f_col}", uniq_vals)
                    if chosen:
                        preview_src = preview_src[df[f_col].astype(str).isin(chosen)]

        if mode.startswith("Head"):
            st.dataframe(preview_src.head(n_show), use_container_width=True)
        elif mode.startswith("Tail"):
            st.dataframe(preview_src.tail(n_show), use_container_width=True)
        else:
            sample_n = min(n_show, len(preview_src))
            st.dataframe(
                preview_src.sample(sample_n, random_state=42) if sample_n > 0 else preview_src,
                use_container_width=True,
            )
        st.caption(f"Filtered row pool: {len(preview_src):,} / {len(df):,}")

    with tab2:
        st.subheader("Column Names, Data Types & Cardinality")
        schema_df = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": df.dtypes.astype(str).values,
                "non_null": df.notna().sum().values,
                "missing": df.isna().sum().values,
                "missing_%": (df.isna().mean() * 100).round(2).values,
                "unique_values": [df[c].nunique(dropna=True) for c in df.columns],
            }
        )
        st.dataframe(schema_df, use_container_width=True)
        st.write("**Numerical columns:**", col_types["numeric"])
        st.write("**Categorical/Text columns:**", col_types["categorical"])

    with tab3:
        st.subheader("Numerical Descriptive Statistics (mean, median, mode, std, min, max, skew)")
        desc_df = dqe.compute_descriptive_stats(df)
        if not desc_df.empty:
            st.dataframe(desc_df, use_container_width=True)
        else:
            st.info("No numerical columns found.")

        if col_types["categorical"]:
            st.subheader("Categorical Summary")
            st.dataframe(df[col_types["categorical"]].describe().T, use_container_width=True)

    with tab4:
        inspect_col = st.selectbox("Select column to inspect value counts", df.columns.tolist())
        top_k = st.slider("Top N values", 5, 50, 20)
        vc = df[inspect_col].value_counts(dropna=False).head(top_k).reset_index()
        vc.columns = [inspect_col, "count"]
        vc["pct"] = (vc["count"] / max(len(df), 1) * 100).round(2)
        st.dataframe(vc, use_container_width=True)


# =========================================================
# PAGE 3: DATA CLEANING (Member 1)
# =========================================================
elif page == "🧹 Data Cleaning":
    st.title("🧹 Interactive Data Cleaning Workspace")

    tabs = st.tabs([
        "1. Hidden Missing & Duplicates",
        "2. Drop & Convert Types",
        "3. Missing Value Imputation",
        "4. Text & Label Cleaning",
        "5. Outliers Handling",
        "6. Audit Log & Exports",
    ])

    with tabs[0]:
        st.subheader("Disguised / Hidden Missing Tokens")
        hidden_df = dqe.detect_hidden_missing(df)
        if hidden_df.empty:
            st.success("No hidden missing tokens detected!")
        else:
            st.dataframe(hidden_df, use_container_width=True)
            custom_tok = st.text_input(
                "Comma-separated tokens to convert to NaN",
                value=", ".join(["Missing", "{}", "[]", "*", "N/A", "NA", "null", "none", "unknown", "?", "-"]),
            )
            if st.button("Convert Hidden Missing Tokens → NaN", type="primary"):
                tokens = [t.strip() for t in custom_tok.split(",") if t.strip()]
                new_df, msg = dqe.apply_replace_hidden_missing(df, tokens=tokens)
                record_step(new_df, msg)
                st.rerun()

        st.divider()
        st.subheader("Duplicate Detection & Removal")
        st.write(f"Exact duplicate rows across all columns: **{df.duplicated().sum():,}**")
        if st.button("Remove Exact Duplicate Rows"):
            new_df, msg = dqe.apply_drop_duplicates(df)
            record_step(new_df, msg)
            st.rerun()

        st.markdown("**Or Deduplicate on Specific Key Column(s)** (optionally keeping the most complete record):")
        key_cols = st.multiselect("Select key column(s)", df.columns.tolist())
        smart_keep = st.checkbox("Smart keep row with MOST non-null values", value=True)
        if key_cols:
            st.write(f"Duplicates on `{key_cols}`: **{df.duplicated(subset=key_cols).sum():,}**")
            if st.button("Deduplicate on Key Column(s)"):
                new_df, msg = dqe.apply_drop_duplicates(df, subset=key_cols, smart_keep_most_complete=smart_keep)
                record_step(new_df, msg)
                st.rerun()

    with tabs[1]:
        st.subheader("Drop Columns (e.g., Constant or 100%-Missing)")
        st.caption(f"Detected constant/empty columns: {col_types['constant']}")
        drop_sel = st.multiselect(
            "Select columns to drop",
            df.columns.tolist(),
            default=col_types["constant"],
        )
        if drop_sel and st.button("Drop Selected Columns", type="primary"):
            new_df, msg = dqe.apply_drop_columns(df, drop_sel)
            record_step(new_df, msg)
            st.rerun()

        st.divider()
        st.subheader("Convert Column Data Type")
        conv_col = st.selectbox("Column to convert", df.columns.tolist(), key="conv_col")
        target_t = st.selectbox("Target dtype", ["numeric", "datetime", "category", "string", "int_nullable"])
        if st.button("Apply Dtype Conversion"):
            new_df, msg = dqe.apply_convert_dtype(df, conv_col, target_t)
            record_step(new_df, msg)
            st.rerun()

    with tabs[2]:
        miss_cols = [c for c in df.columns if df[c].isna().any()]
        if not miss_cols:
            st.success("Zero missing values remain in this dataset!")
        else:
            imp_col = st.selectbox("Target column with NaN", miss_cols)
            na_cnt = int(df[imp_col].isna().sum())
            st.write(f"Missing in `{imp_col}`: **{na_cnt:,}** ({na_cnt / len(df) * 100:.2f}%) | dtype: `{df[imp_col].dtype}`")
            is_num = pd.api.types.is_numeric_dtype(df[imp_col])
            opts = ["median", "mean", "mode", "constant", "knn", "drop_rows"] if is_num else ["mode", "constant", "drop_rows"]
            strat = st.selectbox("Imputation strategy", opts)
            const_val = st.text_input("Constant fill value", value="0" if is_num else "Unknown") if strat == "constant" else None
            knn_k = st.slider("KNN neighbors (k)", 3, 15, 5) if strat == "knn" else 5
            add_ind = st.checkbox("Add binary missingness indicator column (<col>_was_missing)", value=True)
            if strat == "median":
                st.caption("Recommended for skewed numeric columns (robust to outliers).")
            elif strat == "constant" and not is_num:
                st.caption("Recommended for optional survey/MNAR categories so you do not fabricate answers via Mode.")

            if st.button("Apply Imputation", type="primary"):
                try:
                    new_df, msg = dqe.apply_impute_column(
                        df, imp_col, strat, constant_value=const_val, knn_neighbors=knn_k, add_indicator=add_ind
                    )
                    record_step(new_df, msg)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with tabs[3]:
        if not col_types["categorical"]:
            st.info("No categorical/text columns available.")
        else:
            txt_cols = st.multiselect("Select text columns to standardize", col_types["categorical"])
            strip_ws = st.checkbox("Trim & collapse extra whitespace", value=True)
            case_mode = st.selectbox("Change case", ["none", "lower", "upper", "title"])
            if txt_cols and st.button("Standardize Text"):
                new_df, msg = dqe.apply_standardize_text(df, txt_cols, strip_ws=strip_ws, case=case_mode)
                record_step(new_df, msg)
                st.rerun()

            st.divider()
            st.subheader("Merge Inconsistent Category Labels")
            lbl_col = st.selectbox("Categorical column", col_types["categorical"], key="lbl_col")
            old_lbl = st.text_input("Existing label to replace (exact match)")
            new_lbl = st.text_input("New standardized label")
            if old_lbl and new_lbl and st.button("Replace Label"):
                out = df.copy()
                if str(out[lbl_col].dtype) == "category":
                    out[lbl_col] = out[lbl_col].astype("object")
                cnt = int((out[lbl_col] == old_lbl).sum())
                out[lbl_col] = out[lbl_col].replace({old_lbl: new_lbl})
                record_step(out, f"Merged {cnt:,} value(s) in '{lbl_col}': '{old_lbl}' → '{new_lbl}'.")
                st.rerun()

    with tabs[4]:
        out_df = dqe.detect_outliers_summary(df)
        if out_df.empty:
            st.info("No suitable continuous numeric columns detected for outlier analysis.")
        else:
            st.dataframe(out_df, use_container_width=True)
            o_col = st.selectbox("Select column to treat", out_df["column"].tolist())
            o_method = st.selectbox(
                "Treatment method",
                ["log1p_new_col", "clip_iqr", "drop_iqr"],
                help="log1p preserves genuine power-users; clip_iqr caps values at IQR fences; drop_iqr removes outlier rows.",
            )
            if st.button("Apply Outlier Treatment", type="primary"):
                try:
                    new_df, msg = dqe.apply_handle_outliers(df, o_col, method=o_method)
                    record_step(new_df, msg)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with tabs[5]:
        st.subheader("Applied Cleaning Steps Log")
        if st.session_state.cleaning_log:
            for i, m in enumerate(st.session_state.cleaning_log, 1):
                st.markdown(f"{i}. {m}")
        else:
            st.info("No cleaning operations applied yet.")

        st.divider()
        st.subheader("Export Cleaned Dataset & Audit Log")
        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "⬇️ Download Cleaned CSV",
            data=dqe.df_to_csv_bytes(df),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
        e2.download_button(
            "⬇️ Download Cleaned Excel (.xlsx)",
            data=dqe.df_to_excel_bytes(df),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        e3.download_button(
            "⬇️ Download Cleaning Log (.json)",
            data=json.dumps(st.session_state.cleaning_log, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="cleaning_log.json",
            mime="application/json",
            use_container_width=True,
        )


# =========================================================
# PAGE 4: VISUALIZATION (Member 1 — All 8 Chart Types)
# =========================================================
elif page == "📈 Visualization":
    st.title("📈 Interactive Visualization Studio")
    st.caption("Supports all 8 required chart types dynamically on any uploaded dataset.")

    chart_type = st.selectbox(
        "Choose Chart Type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
            "Count Plot",
        ],
    )

    sample_cap = st.slider("Max rows sampled for rendering speed (Scatter/Box/Hist)", 1000, 50000, 15000, step=1000)
    plot_df = df.sample(sample_cap, random_state=42) if len(df) > sample_cap else df

    fig = None
    if chart_type == "Histogram":
        if not col_types["numeric"]:
            st.warning("Dataset has no numeric columns.")
        else:
            x_col = st.selectbox("Numeric column", col_types["numeric"])
            bins = st.slider("Bins", 10, 100, 35)
            log_x = st.checkbox("Apply log1p transform (useful for skewed data)", value=False)
            color_col = st.selectbox("Color group (optional)", ["(None)"] + col_types["categorical"])
            tmp = plot_df.copy()
            col_use = x_col
            if log_x and (tmp[x_col].dropna() >= 0).all():
                col_use = f"log1p({x_col})"
                tmp[col_use] = np.log1p(tmp[x_col])
            fig = px.histogram(
                tmp, x=col_use, nbins=bins,
                color=None if color_col == "(None)" else color_col,
                title=f"Histogram of {col_use}",
            )

    elif chart_type == "Bar Chart":
        cat_col = st.selectbox("Category (X-axis)", df.columns.tolist())
        num_col = st.selectbox("Numeric Value (Y-axis)", ["(Count)"] + col_types["numeric"])
        agg_fn = st.selectbox("Aggregation", ["mean", "median", "sum", "count"]) if num_col != "(Count)" else "count"
        top_n = st.slider("Top N categories", 5, 30, 12)
        if num_col == "(Count)":
            agg_df = df[cat_col].value_counts().head(top_n).reset_index()
            agg_df.columns = [cat_col, "count"]
            fig = px.bar(agg_df, x=cat_col, y="count", title=f"Top {top_n} {cat_col} (Count)")
        else:
            agg_df = (
                df.groupby(cat_col, observed=True)[num_col]
                .agg(agg_fn)
                .sort_values(ascending=False)
                .head(top_n)
                .reset_index()
            )
            fig = px.bar(agg_df, x=cat_col, y=num_col, title=f"{agg_fn.title()} of {num_col} by {cat_col}")

    elif chart_type == "Pie Chart":
        cat_col = st.selectbox("Categorical column", df.columns.tolist())
        top_n = st.slider("Top N slices", 3, 15, 8)
        pie_df = df[cat_col].value_counts().head(top_n).reset_index()
        pie_df.columns = [cat_col, "count"]
        fig = px.pie(pie_df, names=cat_col, values="count", title=f"Distribution of {cat_col} (Top {top_n})")

    elif chart_type == "Box Plot":
        if not col_types["numeric"]:
            st.warning("Dataset has no numeric columns.")
        else:
            y_col = st.selectbox("Numeric column (Y)", col_types["numeric"])
            x_col = st.selectbox("Group by category (optional)", ["(None)"] + col_types["categorical"])
            fig = px.box(
                plot_df,
                x=None if x_col == "(None)" else x_col,
                y=y_col,
                title=f"Box Plot of {y_col}" + (f" by {x_col}" if x_col != "(None)" else ""),
            )

    elif chart_type == "Scatter Plot":
        if len(col_types["numeric"]) < 2:
            st.warning("Need at least 2 numeric columns.")
        else:
            x_col = st.selectbox("X-axis", col_types["numeric"], index=0)
            y_col = st.selectbox("Y-axis", col_types["numeric"], index=1)
            c_col = st.selectbox("Color (optional)", ["(None)"] + df.columns.tolist())
            fig = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color=None if c_col == "(None)" else c_col,
                opacity=0.65,
                title=f"Scatter Plot: {x_col} vs. {y_col}",
            )

    elif chart_type == "Line Chart":
        x_col = st.selectbox("X-axis (time / ordered category)", df.columns.tolist())
        if not col_types["numeric"]:
            st.warning("Need at least 1 numeric column for Y-axis.")
        else:
            y_col = st.selectbox("Y-axis (numeric)", col_types["numeric"])
            agg_fn = st.selectbox("Aggregation per X", ["mean", "median", "sum", "count"])
            line_df = df.groupby(x_col, observed=True)[y_col].agg(agg_fn).reset_index().sort_values(x_col)
            fig = px.line(line_df, x=x_col, y=y_col, markers=True, title=f"{agg_fn.title()} of {y_col} over {x_col}")

    elif chart_type == "Correlation Heatmap":
        if len(col_types["numeric"]) < 2:
            st.warning("Need at least 2 numeric columns.")
        else:
            method = st.radio("Correlation Method", ["spearman", "pearson"], horizontal=True)
            chosen_nums = st.multiselect(
                "Numeric columns",
                col_types["numeric"],
                default=col_types["numeric"][:12],
            )
            if len(chosen_nums) >= 2:
                corr = df[chosen_nums].corr(method=method)
                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title=f"{method.title()} Correlation Heatmap",
                )

    elif chart_type == "Count Plot":
        cat_col = st.selectbox("Categorical column", df.columns.tolist())
        hue_col = st.selectbox("Split / Color by (optional)", ["(None)"] + col_types["categorical"])
        top_n = st.slider("Top N values", 5, 30, 12)
        keep_vals = df[cat_col].value_counts().head(top_n).index
        sub = df[df[cat_col].isin(keep_vals)]
        fig = px.histogram(
            sub,
            x=cat_col,
            color=None if hue_col == "(None)" else hue_col,
            barmode="group",
            title=f"Count Plot of {cat_col} (Top {top_n})",
        )

    if fig is not None:
        fig.update_layout(height=540, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
        st.download_button(
            "⬇️ Download Interactive Chart (HTML)",
            data=html_bytes,
            file_name=f"{chart_type.lower().replace(' ', '_')}.html",
            mime="text/html",
        )


# =========================================================
# PAGE 5: AUTOMATIC DATA QUALITY REPORT (Member 1 — Bonus)
# =========================================================
elif page == "📋 Data Quality Report":
    st.title("📋 Automatic Data Quality Report")
    audit = dqe.generate_quality_audit(df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Score", f"{audit['overall_score']} / 100", audit["grade_label"])
    m2.metric("Completeness", f"{audit['completeness_score']} / 100")
    m3.metric("Uniqueness", f"{audit['uniqueness_score']} / 100")
    m4.metric("Consistency", f"{audit['consistency_score']} / 100")

    st.subheader("1. Actionable Recommendations")
    for r in audit["recommendations"]:
        st.markdown(f"- {r}")

    st.subheader("2. Per-Column Quality Audit")
    st.dataframe(audit["column_summary"], use_container_width=True)

    st.subheader("3. Hidden / Disguised Missing Values")
    if audit["hidden_missing_df"].empty:
        st.success("None detected.")
    else:
        st.dataframe(audit["hidden_missing_df"], use_container_width=True)

    st.subheader("4. Outlier Summary (IQR vs. Z-Score)")
    if audit["outliers_df"].empty:
        st.info("No continuous columns with sufficient variance.")
    else:
        st.dataframe(audit["outliers_df"], use_container_width=True)

    report_html = dqe.build_html_quality_report(audit, dataset_name=st.session_state.dataset_name or "Dataset")
    st.download_button(
        "⬇️ Download Standalone HTML Quality Report",
        data=report_html.encode("utf-8"),
        file_name="Data_Quality_Report.html",
        mime="text/html",
        type="primary",
    )


# =========================================================
# PAGE 6: EDA & PREPROCESSING (Member 2)
# =========================================================
elif page == "🧪 EDA & Preprocessing":
    render_view_module("eda_preprocess", "views/eda_preprocess.py")


# =========================================================
# PAGE 7: COURSE RECOMMENDATIONS (Member 2 — RecSys Engine)
# =========================================================
elif page == "🎯 Course Recommendations":
    render_view_module("recsys_page", "views/recsys_page.py")


# =========================================================
# PAGE 8: MACHINE LEARNING & ENSEMBLE (Member 3)
# =========================================================
elif page == "🤖 Machine Learning & Ensemble":
    render_view_module("ml_models", "views/ml_models.py")
