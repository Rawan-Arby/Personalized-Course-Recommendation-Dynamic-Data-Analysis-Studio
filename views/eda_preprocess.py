import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


def render():
    st.title("EDA, Data Preprocessing & Export")
    st.markdown("Dynamically explore statistics, preprocess features, and export cleaned/processed data.")

    # Get dataset from shared session_state or allow direct upload
    if 'df' in st.session_state and st.session_state['df'] is not None:
        df = st.session_state['df'].copy()
        st.success(f"Using active dataset from session: {df.shape[0]} rows × {df.shape[1]} columns")
    else:
        uploaded_file = st.file_uploader("Upload CSV or Excel dataset", type=['csv', 'xlsx'], key="eda_upload")
        if uploaded_file is None:
            st.info("Please upload a dataset or load one from the Data Explorer/Cleaning page.")
            return
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        st.session_state['df'] = df

    tab1, tab2, tab3 = st.tabs(["1. Exploratory Data Analysis (EDA)", "2. Data Preprocessing", "3. Export & Download"])

    # ================= TAB 1: EDA =================
    with tab1:
        st.subheader("Exploratory Data Analysis (EDA)")

        num_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

        # 1. Descriptive Statistics (Mean, Median, Mode, Std, Min, Max)
        if num_cols:
            st.markdown("### Numerical Summary Statistics")
            summary_df = pd.DataFrame({
                "Mean": df[num_cols].mean(),
                "Median": df[num_cols].median(),
                "Mode": df[num_cols].mode().iloc[0] if not df[num_cols].mode().empty else np.nan,
                "Std Dev": df[num_cols].std(),
                "Min": df[num_cols].min(),
                "Max": df[num_cols].max(),
                "Missing Count": df[num_cols].isnull().sum()
            }).round(3)
            st.dataframe(summary_df, use_container_width=True)

            # 2. Correlation Heatmap
            if len(num_cols) >= 2:
                st.markdown("### Correlation Heatmap")
                corr = df[num_cols].corr()
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
                ax.set_title("Correlation Matrix (Numerical Features)")
                st.pyplot(fig)
        else:
            st.info("No numerical columns found for descriptive statistics.")

        # 3. Categorical Frequency Distribution
        if cat_cols:
            st.markdown("### Frequency Distribution (Categorical)")
            selected_cat = st.selectbox("Select Categorical Column", cat_cols, key="eda_cat")
            freq_df = df[selected_cat].value_counts(dropna=False).reset_index()
            freq_df.columns = [selected_cat, "Count"]
            freq_df["Percentage (%)"] = (freq_df["Count"] / len(df) * 100).round(2)
            st.dataframe(freq_df, use_container_width=True)

        # 4. Dynamic Group-By & Aggregation
        if cat_cols and num_cols:
            st.markdown("### Group-By & Aggregation")
            c1, c2, c3 = st.columns(3)
            group_col = c1.selectbox("Group By", cat_cols, key="grp_col")
            agg_col = c2.selectbox("Aggregate Column", num_cols, key="agg_col")
            agg_func = c3.selectbox("Function", ["mean", "median", "sum", "count", "min", "max"], key="agg_func")

            grouped_df = df.groupby(group_col, dropna=False)[agg_col].agg(agg_func).reset_index()
            st.dataframe(grouped_df, use_container_width=True)

    # ================= TAB 2: PREPROCESSING =================
    with tab2:
        st.subheader("Data Preprocessing")
        st.markdown("Apply encoding, scaling, and feature selection to prepare the dataset for Machine Learning.")

        proc_df = df.copy()
        num_cols = proc_df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        cat_cols = proc_df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

        # 1. Feature Selection (Drop unnecessary columns)
        cols_to_drop = st.multiselect("Select Columns to Drop (e.g., IDs or irrelevant columns)", proc_df.columns.tolist())

        # 2. Encoding Categorical Columns
        encoding_method = st.selectbox(
            "Encoding Method for Categorical Columns",
            ["None", "Label Encoding", "One-Hot Encoding"]
        )
        cols_to_encode = st.multiselect("Select Categorical Columns to Encode", cat_cols) if encoding_method != "None" else []

        # 3. Feature Scaling
        scaling_method = st.selectbox(
            "Feature Scaling Method (Numerical Columns)",
            ["None", "StandardScaler", "MinMaxScaler"]
        )
        cols_to_scale = st.multiselect("Select Numerical Columns to Scale", num_cols) if scaling_method != "None" else []

        if st.button("Apply Preprocessing & Update Session Data"):
            # Drop selected columns
            if cols_to_drop:
                proc_df = proc_df.drop(columns=cols_to_drop)

            # Apply Encoding
            if encoding_method == "Label Encoding" and cols_to_encode:
                le = LabelEncoder()
                for col in cols_to_encode:
                    if col in proc_df.columns:
                        proc_df[col] = le.fit_transform(proc_df[col].astype(str))
            elif encoding_method == "One-Hot Encoding" and cols_to_encode:
                valid_cols = [c for c in cols_to_encode if c in proc_df.columns]
                if valid_cols:
                    proc_df = pd.get_dummies(proc_df, columns=valid_cols, drop_first=True)

            # Apply Scaling
            if scaling_method != "None" and cols_to_scale:
                valid_num_cols = [c for c in cols_to_scale if c in proc_df.columns]
                if valid_num_cols:
                    scaler = StandardScaler() if scaling_method == "StandardScaler" else MinMaxScaler()
                    proc_df[valid_num_cols] = scaler.fit_transform(proc_df[valid_num_cols].fillna(proc_df[valid_num_cols].median()))

            st.session_state['df'] = proc_df
            st.success(f"Preprocessing applied! Updated dataset shape: {proc_df.shape[0]} rows × {proc_df.shape[1]} columns")
            st.dataframe(proc_df.head(), use_container_width=True)

    # ================= TAB 3: EXPORT & DOWNLOAD =================
    with tab3:
        st.subheader("Export & Download")
        export_df = st.session_state['df']

        col1, col2, col3 = st.columns(3)

        # 1. Download CSV
        with col1:
            csv_data = export_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Dataset (CSV)",
                data=csv_data,
                file_name="processed_dataset.csv",
                mime="text/csv"
            )

        # 2. Download Excel
        with col2:
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                export_df.to_excel(writer, index=False, sheet_name='Data')
            excel_buffer.seek(0)
            st.download_button(
                label="Download Dataset (Excel)",
                data=excel_buffer,
                file_name="processed_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

        # 3. Download Text Summary Report
        with col3:
            report_lines = [
                "=== Dataset Analysis Summary Report ===",
                f"Total Rows: {export_df.shape[0]}",
                f"Total Columns: {export_df.shape[1]}",
                f"Total Missing Values: {export_df.isnull().sum().sum()}",
                f"Duplicate Rows: {export_df.duplicated().sum()}",
                "\n--- Column Data Types ---",
                export_df.dtypes.to_string(),
                "\n--- Descriptive Statistics ---",
                export_df.describe().to_string()
            ]
            report_text = "\n".join(report_lines).encode('utf-8')
            st.download_button(
                label="Download Summary Report (TXT)",
                data=report_text,
                file_name="analysis_summary_report.txt",
                mime="text/plain"
            )
