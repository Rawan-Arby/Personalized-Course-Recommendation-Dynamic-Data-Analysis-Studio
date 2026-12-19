"""Course / Item Recommendation & Association Rule Mining view.

Integrates with ``engines/recsys_engine.py`` and consumes shared state from
``app.py`` (``st.session_state["df"]`` and ``st.session_state["dataset_name"]``).

Designed to be dataset-independent: works with any tabular CSV/Excel dataset
(including large educational datasets such as ``CNPC_cleaned.csv``).
"""

from __future__ import annotations

import inspect
import io
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from engines import recsys_engine as re_mod
    _ENGINE_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - runtime guard in Streamlit
    re_mod = None
    _ENGINE_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
# Heuristic & defensive adapter helpers
# ---------------------------------------------------------------------------

_USER_HINTS = (
    "id_student", "student_id", "user_id", "userid", "learner", "customer_id",
    "student", "user", "customer", "member", "account", "client", "uid",
)
_ITEM_HINTS = (
    "code_module", "course_id", "course", "item_id", "itemid", "module",
    "subject", "product_id", "product", "movie", "title", "item", "sku",
)
_VALUE_HINTS = (
    "nevents", "ndays_act", "sum_click", "rating", "score", "grade",
    "final_result", "weight", "interaction", "count", "clicks", "views",
    "value", "amount", "hours", "duration",
)


def _find_best_column(
    columns: Sequence[str],
    hints: Sequence[str],
    exclude: Optional[Iterable[str]] = None,
    prefer_numeric: bool = False,
    df: Optional[pd.DataFrame] = None,
) -> Optional[str]:
    """Select the most plausible column index using substring hints."""
    excluded = set(exclude or [])
    candidates = [c for c in columns if c not in excluded]
    if not candidates:
        return None

    lowered = {c: c.lower() for c in candidates}
    for hint in hints:
        for col in candidates:
            if hint in lowered[col]:
                if prefer_numeric and df is not None and not pd.api.types.is_numeric_dtype(df[col]):
                    continue
                return col

    if prefer_numeric and df is not None:
        num_cols = [c for c in candidates if pd.api.types.is_numeric_dtype(df[col])]
        if num_cols:
            return num_cols[0]
    return candidates[0]


def _normalize_weights(raw_weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize non-negative component weights so they sum to 1.0."""
    cleaned = {k: max(0.0, float(v)) for k, v in raw_weights.items()}
    total = sum(cleaned.values())
    if total <= 0:
        n = len(cleaned) or 1
        return {k: 1.0 / n for k in cleaned}
    return {k: round(v / total, 4) for k, v in cleaned.items()}


def _accepted_kwargs(func: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter ``kwargs`` to only those accepted by ``func``'s signature."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return kwargs

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _safe_instantiate(cls: Any, **kwargs: Any) -> Any:
    """Instantiate a recommender class passing only supported init arguments."""
    filtered = _accepted_kwargs(cls.__init__, kwargs)
    return cls(**filtered)


def _safe_fit(
    model: Any,
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    value_col: Optional[str],
) -> Any:
    """Fit a recommender respecting optional ``value_col`` parameter conventions."""
    fit_kwargs: Dict[str, Any] = {
        "df": df,
        "user_col": user_col,
        "item_col": item_col,
        "value_col": value_col,
    }
    filtered = _accepted_kwargs(model.fit, fit_kwargs)
    if "df" in filtered:
        fitted = model.fit(**filtered)
    else:
        fitted = model.fit(df, user_col, item_col, value_col)
    return model if fitted is None else fitted


def _safe_recommend(
    model: Any,
    user_id: Any,
    top_k: int,
    exclude_seen: bool,
) -> List[Tuple[str, float]]:
    """Invoke ``model.recommend`` and normalize output into ``[(item, score), ...]``."""
    call_kwargs = _accepted_kwargs(
        model.recommend,
        {"user_id": user_id, "top_k": top_k, "exclude_seen": exclude_seen},
    )
    recs = model.recommend(**call_kwargs) if "user_id" in call_kwargs else model.recommend(user_id, top_k, exclude_seen)
    if recs is None:
        return []
    if isinstance(recs, pd.DataFrame):
        if recs.shape[1] >= 2:
            return [(str(r.iloc[0]), float(r.iloc[1])) for _, r in recs.iterrows()]
        return [(str(r.iloc[0]), 0.0) for _, r in recs.iterrows()]
    normalized: List[Tuple[str, float]] = []
    for entry in recs:
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            normalized.append((str(entry[0]), float(entry[1])))
        elif isinstance(entry, dict):
            item_key = next((k for k in ("item", "item_id", "course", "name") if k in entry), None)
            score_key = next((k for k in ("score", "predicted_score", "weight", "rating") if k in entry), None)
            if item_key is not None:
                normalized.append((str(entry[item_key]), float(entry.get(score_key, 0.0)) if score_key else 0.0))
        else:
            normalized.append((str(entry), 0.0))
    return normalized


def _build_transactions_safe(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    max_users: Optional[int] = None,
) -> List[List[str]]:
    """Build per-user item baskets using ``recsys_engine.build_user_transactions``."""
    work_df = df[[user_col, item_col]].dropna().copy()
    work_df[item_col] = work_df[item_col].astype(str)
    if max_users is not None and work_df[user_col].nunique() > max_users:
        top_users = work_df[user_col].value_counts().head(max_users).index
        work_df = work_df[work_df[user_col].isin(top_users)]

    fn = getattr(re_mod, "build_user_transactions", None) if re_mod is not None else None
    if callable(fn):
        kwargs = _accepted_kwargs(
            fn,
            {"df": work_df, "user_col": user_col, "item_col": item_col},
        )
        try:
            tx = fn(**kwargs) if kwargs else fn(work_df, user_col, item_col)
            if isinstance(tx, dict):
                return [list(dict.fromkeys(map(str, items))) for items in tx.values() if items]
            return [list(dict.fromkeys(map(str, items))) for items in tx if items]
        except Exception:
            pass

    grouped = (
        work_df.groupby(user_col)[item_col]
        .apply(lambda s: list(dict.fromkeys(s.tolist())))
        .tolist()
    )
    return [b for b in grouped if len(b) > 0]


def _run_mining_safe(
    algorithm: str,
    transactions: List[List[str]],
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: int,
    backend: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Call ``apriori_mine`` or ``fpgrowth_mine`` returning ``(itemsets_df, rules_df)``."""
    fn_name = "apriori_mine" if algorithm == "Apriori" else "fpgrowth_mine"
    fn = getattr(re_mod, fn_name)
    kwargs = _accepted_kwargs(
        fn,
        {
            "transactions": transactions,
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_len": max_len,
            "backend": backend,
        },
    )
    result = fn(**kwargs)
    if isinstance(result, tuple) and len(result) == 2:
        itemsets_df, rules_df = result
    else:
        itemsets_df, rules_df = pd.DataFrame(), result if isinstance(result, pd.DataFrame) else pd.DataFrame()
    return (
        itemsets_df if isinstance(itemsets_df, pd.DataFrame) else pd.DataFrame(),
        rules_df if isinstance(rules_df, pd.DataFrame) else pd.DataFrame(),
    )


def _format_rule_df(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Convert frozenset/list columns into readable comma-separated strings for display."""
    if rules_df is None or rules_df.empty:
        return pd.DataFrame()
    out = rules_df.copy()
    for col in out.columns:
        if out[col].apply(lambda v: isinstance(v, (frozenset, set, list, tuple))).any():
            out[col] = out[col].apply(
                lambda v: ", ".join(sorted(map(str, v)))
                if isinstance(v, (frozenset, set, list, tuple))
                else str(v)
            )
    return out


def _as_item_set(val: Any) -> set:
    if isinstance(val, (frozenset, set, list, tuple)):
        return {str(x) for x in val}
    if isinstance(val, str):
        return {p.strip() for p in val.split(",") if p.strip()}
    return {str(val)}


def _extract_rule_recommendations(
    rules_df: pd.DataFrame,
    selected_items: Sequence[str],
    top_k: int = 10,
) -> pd.DataFrame:
    """Recommend consequent items triggered by rules whose antecedents match ``selected_items``."""
    if rules_df is None or rules_df.empty or not selected_items:
        return pd.DataFrame()

    ant_col = next((c for c in ("antecedents", "antecedent", "lhs") if c in rules_df.columns), None)
    con_col = next((c for c in ("consequents", "consequent", "rhs") if c in rules_df.columns), None)
    if ant_col is None or con_col is None:
        return pd.DataFrame()

    chosen = set(map(str, selected_items))
    rows: List[Dict[str, Any]] = []
    for _, row in rules_df.iterrows():
        ants = _as_item_set(row[ant_col])
        cons = _as_item_set(row[con_col]) - chosen
        if ants and ants.issubset(chosen) and cons:
            for item in cons:
                rows.append(
                    {
                        "Recommended Item": item,
                        "Triggered By": ", ".join(sorted(ants)),
                        "Support": float(row["support"]) if "support" in rules_df.columns else np.nan,
                        "Confidence": float(row["confidence"]) if "confidence" in rules_df.columns else np.nan,
                        "Lift": float(row["lift"]) if "lift" in rules_df.columns else np.nan,
                    }
                )
    if not rows:
        return pd.DataFrame()

    rec_df = pd.DataFrame(rows)
    sort_cols = [c for c in ("Lift", "Confidence", "Support") if c in rec_df.columns and rec_df[c].notna().any()]
    if sort_cols:
        rec_df = rec_df.sort_values(sort_cols, ascending=False)
    rec_df = rec_df.drop_duplicates(subset=["Recommended Item"], keep="first").head(top_k).reset_index(drop=True)
    return rec_df


def _filter_interactions(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    value_col: Optional[str],
    min_user_inter: int,
    min_item_inter: int,
    max_rows: Optional[int],
    random_state: int = 42,
) -> pd.DataFrame:
    """Clean missing IDs, coerce value column, filter sparse users/items, and optionally sample."""
    cols = [user_col, item_col] + ([value_col] if value_col and value_col != item_col and value_col != user_col else [])
    work = df[cols].dropna(subset=[user_col, item_col]).copy()
    work[user_col] = work[user_col].astype(str)
    work[item_col] = work[item_col].astype(str)

    if value_col:
        work[value_col] = pd.to_numeric(work[value_col], errors="coerce").fillna(1.0)
    else:
        work["_interaction_value"] = 1.0

    if max_rows is not None and len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=random_state)

    if min_user_inter > 1:
        u_counts = work[user_col].value_counts()
        work = work[work[user_col].isin(u_counts[u_counts >= min_user_inter].index)]
    if min_item_inter > 1:
        i_counts = work[item_col].value_counts()
        work = work[work[item_col].isin(i_counts[i_counts >= min_item_inter].index)]

    return work.reset_index(drop=True)


def _model_display_to_class(model_label: str) -> Any:
    mapping = {
        "Popularity": re_mod.PopularityRecommender,
        "Item-Based CF": re_mod.ItemBasedCF,
        "User-Based CF": re_mod.UserBasedCF,
        "SVD Matrix Factorization": re_mod.SVDRecommender,
        "Association Rules": re_mod.AssociationRuleRecommender,
        "Hybrid Ensemble": re_mod.HybridRecommender,
    }
    return mapping[model_label]


def _build_model_from_params(model_label: str, params: Dict[str, Any]) -> Any:
    cls = _model_display_to_class(model_label)
    if model_label == "Popularity":
        return _safe_instantiate(cls)
    if model_label == "Item-Based CF":
        return _safe_instantiate(
            cls,
            similarity=params["cf_similarity"],
            shrinkage=params["shrinkage"],
            n_neighbors=params["n_neighbors"],
        )
    if model_label == "User-Based CF":
        return _safe_instantiate(
            cls,
            similarity=params["cf_similarity"],
            n_neighbors=params["n_neighbors"],
            shrinkage=params["shrinkage"],
        )
    if model_label == "SVD Matrix Factorization":
        return _safe_instantiate(
            cls,
            n_components=params["n_components"],
            random_state=params["random_state"],
        )
    if model_label == "Association Rules":
        return _safe_instantiate(
            cls,
            min_support=params["min_support"],
            min_confidence=params["min_confidence"],
            min_lift=params["min_lift"],
        )
    if model_label == "Hybrid Ensemble":
        return _safe_instantiate(
            cls,
            weights=params["weights"],
            cf_similarity=params["cf_similarity"],
            min_support=params["min_support"],
        )
    raise ValueError(f"Unsupported model label: {model_label}")


def _dataset_signature(df: pd.DataFrame, dataset_name: str, user_col: str, item_col: str, value_col: Optional[str]) -> Tuple[Any, ...]:
    return (dataset_name, len(df), tuple(df.columns), user_col, item_col, value_col)


def _ensure_dataset_loaded() -> Tuple[Optional[pd.DataFrame], str]:
    """Retrieve active dataset from ``st.session_state`` or offer inline fallback upload."""
    df = st.session_state.get("df")
    dataset_name = st.session_state.get("dataset_name", "Active Dataset")

    if isinstance(df, pd.DataFrame) and not df.empty:
        return df, str(dataset_name)

    st.warning("No dataset is currently loaded in session state. Upload a CSV or Excel file below, or load one from the Dashboard.")
    uploaded = st.file_uploader(
        "Upload interaction dataset (CSV / XLSX)",
        type=["csv", "xlsx", "xls"],
        key="recsys_fallback_uploader",
    )
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                loaded = pd.read_csv(uploaded)
            else:
                loaded = pd.read_excel(uploaded)
            st.session_state["df"] = loaded
            st.session_state["dataset_name"] = uploaded.name
            st.success(f"Loaded **{uploaded.name}** ({loaded.shape[0]:,} rows × {loaded.shape[1]} columns).")
            return loaded, uploaded.name
        except Exception as exc:
            st.error(f"Failed to read uploaded file: {exc}")
    return None, str(dataset_name)


def _render_sidebar_or_mapping(df: pd.DataFrame) -> Tuple[str, str, Optional[str], pd.DataFrame]:
    """Render column-mapping and filtering controls and return filtered interaction data."""
    columns = list(df.columns)
    default_user = _find_best_column(columns, _USER_HINTS)
    default_item = _find_best_column(columns, _ITEM_HINTS, exclude=[default_user] if default_user else None)
    default_value = _find_best_column(
        columns,
        _VALUE_HINTS,
        exclude=[c for c in (default_user, default_item) if c],
        prefer_numeric=True,
        df=df,
    )

    with st.expander("Interaction Mapping & Performance Controls", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            user_col = st.selectbox(
                "User / Student ID column",
                options=columns,
                index=columns.index(default_user) if default_user in columns else 0,
                key="recsys_user_col",
            )
        with c2:
            item_options = [c for c in columns if c != user_col] or columns
            item_idx = item_options.index(default_item) if default_item in item_options else 0
            item_col = st.selectbox(
                "Item / Course column",
                options=item_options,
                index=item_idx,
                key="recsys_item_col",
            )
        with c3:
            val_choices = ["(Implicit binary = 1.0)"] + [c for c in columns if c not in (user_col, item_col)]
            val_default_idx = val_choices.index(default_value) if default_value in val_choices else 0
            val_choice = st.selectbox(
                "Interaction / Rating column (optional)",
                options=val_choices,
                index=val_default_idx,
                key="recsys_value_col",
            )
            value_col = None if val_choice == "(Implicit binary = 1.0)" else val_choice

        f1, f2, f3 = st.columns(3)
        with f1:
            min_user = st.number_input("Min interactions per user", min_value=1, max_value=100, value=1, step=1, key="recsys_min_user")
        with f2:
            min_item = st.number_input("Min interactions per item", min_value=1, max_value=500, value=1, step=1, key="recsys_min_item")
        with f3:
            large_dataset = len(df) > 50_000
            use_sample = st.checkbox(
                f"Sample rows for faster training (dataset has {len(df):,} rows)",
                value=large_dataset,
                key="recsys_use_sample",
            )
            max_rows: Optional[int] = None
            if use_sample:
                total_rows = max(1, int(len(df)))
                min_sample = min(1_000, total_rows)
                max_rows = int(
                    st.number_input(
                        "Max rows to keep",
                        min_value=min_sample,
                        max_value=total_rows,
                        value=min(30_000, total_rows),
                        step=min(1_000, max(1, total_rows // 10)),
                        key="recsys_max_rows",
                    )
                )

    filtered = _filter_interactions(
        df=df,
        user_col=user_col,
        item_col=item_col,
        value_col=value_col,
        min_user_inter=int(min_user),
        min_item_inter=int(min_item),
        max_rows=max_rows,
    )
    return user_col, item_col, value_col, filtered


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------

def _render_overview_tab(
    work_df: pd.DataFrame,
    user_col: str,
    item_col: str,
    value_col: Optional[str],
    dataset_name: str,
) -> None:
    n_rows = len(work_df)
    n_users = work_df[user_col].nunique()
    n_items = work_df[item_col].nunique()
    possible = n_users * n_items
    sparsity = (1.0 - (n_rows / possible)) * 100.0 if possible > 0 else 0.0
    avg_per_user = n_rows / n_users if n_users > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dataset", dataset_name[:18] + ("…" if len(dataset_name) > 18 else ""))
    k2.metric("Interactions", f"{n_rows:,}")
    k3.metric("Unique Users", f"{n_users:,}")
    k4.metric("Unique Items", f"{n_items:,}")
    k5.metric("Matrix Sparsity", f"{sparsity:.2f}%", delta=f"{avg_per_user:.1f} / user", delta_color="off")

    left, right = st.columns(2)
    with left:
        top_items = work_df[item_col].value_counts().head(15).reset_index()
        top_items.columns = [item_col, "Interactions"]
        fig_items = px.bar(
            top_items.iloc[::-1],
            x="Interactions",
            y=item_col,
            orientation="h",
            title="Top 15 Most Popular Items / Courses",
            color="Interactions",
            color_continuous_scale="Teal",
        )
        fig_items.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_items, use_container_width=True)

    with right:
        user_activity = work_df.groupby(user_col).size().reset_index(name="Interactions")
        fig_users = px.histogram(
            user_activity,
            x="Interactions",
            nbins=min(40, max(5, int(user_activity["Interactions"].nunique()))),
            title="User Activity Distribution (Interactions per User)",
            color_discrete_sequence=["#2563EB"],
        )
        fig_users.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_users, use_container_width=True)

    if value_col and value_col in work_df.columns:
        st.caption(f"Interaction signal summary for **{value_col}**")
        st.dataframe(work_df[[value_col]].describe().T, use_container_width=True)

    with st.expander("Preview Filtered Interaction Table (first 100 rows)"):
        st.dataframe(work_df.head(100), use_container_width=True)


def _render_models_tab(
    work_df: pd.DataFrame,
    user_col: str,
    item_col: str,
    value_col: Optional[str],
) -> None:
    st.subheader("Train & Query Recommendation Models")

    model_options = [
        "Popularity",
        "Item-Based CF",
        "User-Based CF",
        "SVD Matrix Factorization",
        "Association Rules",
        "Hybrid Ensemble",
    ]
    selected_model = st.selectbox("Algorithm", options=model_options, key="recsys_selected_model")

    params: Dict[str, Any] = {}
    with st.container():
        if selected_model in ("Item-Based CF", "User-Based CF"):
            c1, c2, c3 = st.columns(3)
            with c1:
                params["cf_similarity"] = st.selectbox("Similarity Metric", ["cosine", "pearson", "jaccard"], key="recsys_cf_sim")
            with c2:
                params["n_neighbors"] = st.slider("Neighbors (User-CF)", 5, 100, 25, step=5, key="recsys_cf_k")
            with c3:
                params["shrinkage"] = st.slider("Shrinkage (Item-CF)", 0.0, 100.0, 10.0, step=5.0, key="recsys_cf_shrink")

        elif selected_model == "SVD Matrix Factorization":
            max_comp = max(2, min(50, work_df[item_col].nunique() - 1, work_df[user_col].nunique() - 1))
            c1, c2 = st.columns(2)
            with c1:
                params["n_components"] = st.slider(
                    "Latent Components",
                    min_value=1,
                    max_value=max_comp,
                    value=min(10, max_comp),
                    key="recsys_svd_comp",
                )
            with c2:
                params["random_state"] = int(st.number_input("Random State", min_value=0, max_value=9999, value=42, key="recsys_svd_rs"))

        elif selected_model == "Association Rules":
            c1, c2, c3 = st.columns(3)
            with c1:
                params["min_support"] = st.slider("Min Support", 0.005, 0.5, 0.05, step=0.005, format="%.3f", key="recsys_ar_sup")
            with c2:
                params["min_confidence"] = st.slider("Min Confidence", 0.05, 1.0, 0.30, step=0.05, key="recsys_ar_conf")
            with c3:
                params["min_lift"] = st.slider("Min Lift", 0.5, 5.0, 1.0, step=0.1, key="recsys_ar_lift")

        elif selected_model == "Hybrid Ensemble":
            c1, c2 = st.columns(2)
            with c1:
                params["cf_similarity"] = st.selectbox("CF Similarity", ["cosine", "pearson", "jaccard"], key="recsys_hyb_sim")
            with c2:
                params["min_support"] = st.slider("Association Min Support", 0.005, 0.5, 0.05, step=0.005, format="%.3f", key="recsys_hyb_sup")

            st.caption("Component Weights (automatically normalized to sum to 1.0)")
            w1, w2, w3, w4 = st.columns(4)
            raw_weights = {
                "popularity": w1.slider("Popularity", 0.0, 1.0, 0.15, 0.05, key="recsys_w_pop"),
                "item_cf": w2.slider("Item-CF", 0.0, 1.0, 0.35, 0.05, key="recsys_w_itemcf"),
                "svd": w3.slider("SVD", 0.0, 1.0, 0.30, 0.05, key="recsys_w_svd"),
                "assoc": w4.slider("Association Rules", 0.0, 1.0, 0.20, 0.05, key="recsys_w_assoc"),
            }
            params["weights"] = _normalize_weights(raw_weights)
            st.info("Normalized weights: " + ", ".join(f"**{k}**: {v:.2f}" for k, v in params["weights"].items()))

    effective_val_col = value_col if value_col else "_interaction_value"
    train_clicked = st.button(f"Train {selected_model}", type="primary", key="recsys_train_btn")

    if train_clicked:
        with st.spinner(f"Training {selected_model} on {len(work_df):,} interactions…"):
            start = time.perf_counter()
            try:
                model = _build_model_from_params(selected_model, params)
                model = _safe_fit(model, work_df, user_col, item_col, effective_val_col)
                elapsed = time.perf_counter() - start
                st.session_state["recsys_trained_models"][selected_model] = model
                st.session_state["recsys_active_model_name"] = selected_model
                st.session_state["recsys_fit_times"][selected_model] = elapsed
                st.success(f"**{selected_model}** trained in {elapsed:.2f}s.")
            except Exception as exc:
                st.error(f"Training failed for **{selected_model}**: {exc}")

    trained_models: Dict[str, Any] = st.session_state.get("recsys_trained_models", {})
    if not trained_models:
        st.info("Train at least one model above to generate personalized recommendations.")
        return

    st.divider()
    st.subheader("Generate Recommendations for a User")

    active_options = list(trained_models.keys())
    default_active = st.session_state.get("recsys_active_model_name", active_options[0])
    default_idx = active_options.index(default_active) if default_active in active_options else 0

    q1, q2, q3, q4 = st.columns([2, 2, 1, 1])
    with q1:
        query_model_name = st.selectbox("Trained Model", options=active_options, index=default_idx, key="recsys_query_model")
    unique_users = sorted(work_df[user_col].unique().tolist())
    max_dropdown = 2_000
    with q2:
        if len(unique_users) <= max_dropdown:
            target_user = st.selectbox("User / Student ID", options=unique_users, key="recsys_target_user")
        else:
            target_user = st.text_input(
                f"User / Student ID (showing first match out of {len(unique_users):,})",
                value=str(unique_users[0]),
                key="recsys_target_user_text",
            )
    with q3:
        top_k = st.slider("Top-K", min_value=1, max_value=30, value=10, key="recsys_top_k")
    with q4:
        exclude_seen = st.checkbox("Exclude seen", value=True, key="recsys_exclude_seen")

    model = trained_models[query_model_name]
    if st.button("Get Recommendations", key="recsys_predict_btn"):
        try:
            recs = _safe_recommend(model, target_user, top_k=int(top_k), exclude_seen=bool(exclude_seen))
            st.session_state["recsys_last_recs"] = (query_model_name, target_user, recs)
        except Exception as exc:
            st.error(f"Could not generate recommendations for user `{target_user}`: {exc}")

    last = st.session_state.get("recsys_last_recs")
    if last is not None:
        m_name, u_id, recs = last
        st.markdown(f"**Recommendations from `{m_name}` for User `{u_id}`**")
        if not recs:
            st.warning("No recommendations returned. Try disabling 'Exclude seen', lowering thresholds, or picking a more active user.")
        else:
            rec_df = pd.DataFrame(recs, columns=["Item", "Score"])
            rec_df.insert(0, "Rank", range(1, len(rec_df) + 1))

            left, right = st.columns([1.2, 1.3])
            with left:
                st.dataframe(rec_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Recommendations (CSV)",
                    data=rec_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"recommendations_{u_id}.csv",
                    mime="text/csv",
                )
            with right:
                fig_rec = px.bar(
                    rec_df.iloc[::-1],
                    x="Score",
                    y="Item",
                    orientation="h",
                    title=f"Top {len(rec_df)} Scores ({m_name})",
                    color="Score",
                    color_continuous_scale="Blues",
                )
                fig_rec.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
                st.plotly_chart(fig_rec, use_container_width=True)

            with st.expander(f"Inspect Seen History for User `{u_id}`"):
                seen_df = work_df[work_df[user_col] == str(u_id)]
                if seen_df.empty:
                    st.caption("No recorded interactions for this user in the filtered sample (cold-start user).")
                else:
                    st.dataframe(seen_df.head(50), use_container_width=True)

    # Optional model persistence via joblib
    with st.expander("Export Trained Model Artifact (.joblib)"):
        try:
            buf = io.BytesIO()
            joblib.dump(model, buf)
            buf.seek(0)
            safe_name = query_model_name.lower().replace(" ", "_").replace("-", "_")
            st.download_button(
                label=f"Download {query_model_name} (.joblib)",
                data=buf.getvalue(),
                file_name=f"recsys_{safe_name}.joblib",
                mime="application/octet-stream",
            )
        except Exception as exc:
            st.caption(f"Model export unavailable for this instance: {exc}")


def _render_association_tab(
    work_df: pd.DataFrame,
    user_col: str,
    item_col: str,
) -> None:
    st.subheader("Association Rule Mining (Apriori & FP-Growth)")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        algo = st.radio("Algorithm", ["FP-Growth", "Apriori"], horizontal=True, key="recsys_mine_algo")
    with c2:
        min_support = st.slider("Min Support", 0.005, 0.5, 0.05, step=0.005, format="%.3f", key="recsys_mine_sup")
    with c3:
        min_confidence = st.slider("Min Confidence", 0.05, 1.0, 0.30, step=0.05, key="recsys_mine_conf")
    with c4:
        min_lift = st.slider("Min Lift", 0.5, 5.0, 1.0, step=0.1, key="recsys_mine_lift")

    p1, p2, p3 = st.columns(3)
    with p1:
        max_len = st.slider("Max Itemset Length", 2, 6, 3, key="recsys_mine_maxlen")
    with p2:
        backend = st.selectbox("Execution Backend", ["auto", "mlxtend", "native"], key="recsys_mine_backend")
    with p3:
        max_tx_users = st.number_input(
            "Max Users / Baskets",
            min_value=100,
            max_value=max(100, int(work_df[user_col].nunique())),
            value=min(5_000, max(100, int(work_df[user_col].nunique()))),
            step=500,
            key="recsys_mine_max_users",
        )

    if st.button(f"Run {algo}", type="primary", key="recsys_run_mining"):
        with st.spinner(f"Building user transactions and running {algo}…"):
            try:
                transactions = _build_transactions_safe(work_df, user_col, item_col, max_users=int(max_tx_users))
                if not transactions:
                    st.warning("No valid transactions found.")
                    return
                itemsets_df, rules_df = _run_mining_safe(
                    algorithm=algo,
                    transactions=transactions,
                    min_support=float(min_support),
                    min_confidence=float(min_confidence),
                    min_lift=float(min_lift),
                    max_len=int(max_len),
                    backend=backend,
                )
                st.session_state["recsys_assoc_itemsets"] = itemsets_df
                st.session_state["recsys_assoc_rules"] = rules_df
                st.session_state["recsys_assoc_meta"] = (algo, len(transactions))
                st.success(f"Mined **{len(itemsets_df):,}** frequent itemsets and **{len(rules_df):,}** rules across **{len(transactions):,}** baskets.")
            except Exception as exc:
                st.error(f"Association mining failed: {exc}")

    itemsets_df: pd.DataFrame = st.session_state.get("recsys_assoc_itemsets", pd.DataFrame())
    rules_df: pd.DataFrame = st.session_state.get("recsys_assoc_rules", pd.DataFrame())
    meta = st.session_state.get("recsys_assoc_meta")

    if meta is None:
        st.info("Configure thresholds and click Run to mine frequent itemsets and association rules.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", meta[0])
    m2.metric("Transactions", f"{meta[1]:,}")
    m3.metric("Frequent Itemsets", f"{len(itemsets_df):,}")
    m4.metric("Rules Found", f"{len(rules_df):,}")

    if not rules_df.empty:
        formatted_rules = _format_rule_df(rules_df)
        if all(c in rules_df.columns for c in ("support", "confidence", "lift")):
            hover_cols = [c for c in formatted_rules.columns if c not in ("support", "confidence", "lift")][:4]
            fig_rules = px.scatter(
                formatted_rules,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                hover_data=hover_cols,
                title="Association Rules: Support vs Confidence (sized & colored by Lift)",
                color_continuous_scale="Viridis",
            )
            fig_rules.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_rules, use_container_width=True)

        st.markdown("**Top Association Rules**")
        st.dataframe(formatted_rules.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Association Rules (CSV)",
            data=formatted_rules.to_csv(index=False).encode("utf-8"),
            file_name=f"association_rules_{meta[0].lower().replace('-', '')}.csv",
            mime="text/csv",
        )

        # What-if item basket recommender
        st.divider()
        st.markdown("**Interactive Basket / Course-Path What-If Explorer**")
        all_items = sorted(work_df[item_col].unique().tolist())
        selected_items = st.multiselect(
            "Select items/courses a learner has already completed:",
            options=all_items[:500],
            key="recsys_whatif_items",
        )
        if selected_items:
            matched = _extract_rule_recommendations(rules_df, selected_items, top_k=10)
            if matched.empty:
                st.caption("No matching rules had antecedents contained in your selected items. Try lowering Min Support/Confidence.")
            else:
                st.dataframe(matched, use_container_width=True, hide_index=True)
    else:
        st.warning("No association rules met the current thresholds. Try lowering Min Support or Min Confidence.")

    if not itemsets_df.empty:
        with st.expander(f"View Frequent Itemsets ({len(itemsets_df):,} total)"):
            formatted_is = _format_rule_df(itemsets_df)
            st.dataframe(formatted_is.head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Frequent Itemsets (CSV)",
                data=formatted_is.to_csv(index=False).encode("utf-8"),
                file_name=f"frequent_itemsets_{meta[0].lower().replace('-', '')}.csv",
                mime="text/csv",
            )


def _render_benchmark_tab(
    work_df: pd.DataFrame,
    user_col: str,
    item_col: str,
    value_col: Optional[str],
) -> None:
    st.subheader("Model Benchmarking & Offline Evaluation")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        top_k = st.slider("Evaluation K", min_value=1, max_value=20, value=5, key="recsys_bm_k")
    with c2:
        test_ratio = st.slider("Test Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05, key="recsys_bm_ratio")
    with c3:
        max_eval_users = st.number_input(
            "Max Eval Users",
            min_value=20,
            max_value=max(20, int(work_df[user_col].nunique())),
            value=min(200, max(20, int(work_df[user_col].nunique()))),
            step=20,
            key="recsys_bm_users",
        )
    with c4:
        random_state = int(st.number_input("Random Seed", min_value=0, max_value=9999, value=42, key="recsys_bm_rs"))

    model_choices = [
        "Popularity",
        "Item-Based CF",
        "User-Based CF",
        "SVD Matrix Factorization",
        "Association Rules",
        "Hybrid Ensemble",
    ]
    selected_models = st.multiselect(
        "Models to Benchmark",
        options=model_choices,
        default=["Popularity", "Item-Based CF", "SVD Matrix Factorization"],
        key="recsys_bm_models",
    )

    effective_val_col = value_col if value_col else "_interaction_value"

    if st.button("Run Benchmark Suite", type="primary", key="recsys_run_bm"):
        if not selected_models:
            st.warning("Select at least one model to benchmark.")
            return

        bm_fn = getattr(re_mod, "benchmark_models", None)
        if not callable(bm_fn):
            st.error("`recsys_engine.benchmark_models` was not found in `engines/recsys_engine.py`.")
            return

        with st.spinner("Evaluating selected recommenders (this may take a moment on large datasets)…"):
            try:
                default_params = {
                    "cf_similarity": "cosine",
                    "shrinkage": 10.0,
                    "n_neighbors": 25,
                    "n_components": max(1, min(10, work_df[item_col].nunique() - 1, work_df[user_col].nunique() - 1)),
                    "random_state": random_state,
                    "min_support": 0.05,
                    "min_confidence": 0.30,
                    "min_lift": 1.0,
                    "weights": {"popularity": 0.15, "item_cf": 0.35, "svd": 0.30, "assoc": 0.20},
                }
                model_factories = {
                    name: _build_model_from_params(name, default_params)
                    for name in selected_models
                }
                bm_kwargs = _accepted_kwargs(
                    bm_fn,
                    {
                        "df": work_df,
                        "user_col": user_col,
                        "item_col": item_col,
                        "value_col": effective_val_col,
                        "models": model_factories,
                        "top_k": int(top_k),
                        "k": int(top_k),
                        "test_ratio": float(test_ratio),
                        "test_size": float(test_ratio),
                        "max_users": int(max_eval_users),
                        "random_state": random_state,
                    },
                )
                result_df = bm_fn(**bm_kwargs)
                if not isinstance(result_df, pd.DataFrame):
                    result_df = pd.DataFrame(result_df)
                st.session_state["recsys_benchmark_df"] = result_df
                st.success("Benchmark completed.")
            except Exception as exc:
                st.error(f"Benchmarking failed: {exc}")

    bm_df: pd.DataFrame = st.session_state.get("recsys_benchmark_df", pd.DataFrame())
    if bm_df.empty:
        st.info("Select models and click **Run Benchmark Suite** to compare offline ranking metrics.")
        return

    st.markdown("**Benchmark Comparison Table**")
    bm_display = bm_df.reset_index(drop=True)
    numeric_cols = [c for c in bm_display.columns if pd.api.types.is_numeric_dtype(bm_display[c])]
    higher_better = [
        c for c in numeric_cols
        if not any(tok in c.lower() for tok in ("time", "rmse", "mae", "latency", "sec", "ms"))
    ]
    styled = (
        bm_display.style.highlight_max(subset=higher_better, color="#D1FAE5")
        if higher_better
        else bm_display
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Identify model name column and ranking metric columns for grouped plot
    label_col = next((c for c in bm_display.columns if not pd.api.types.is_numeric_dtype(bm_display[c])), None)
    plot_metrics = [c for c in numeric_cols if not any(tok in c.lower() for tok in ("time", "sec", "latency", "ms"))]
    if label_col and plot_metrics:
        melted = bm_display.melt(id_vars=[label_col], value_vars=plot_metrics, var_name="Metric", value_name="Score")
        fig_bm = px.bar(
            melted,
            x="Metric",
            y="Score",
            color=label_col,
            barmode="group",
            title=f"Offline Evaluation Comparison (Top-{top_k})",
        )
        fig_bm.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_bm, use_container_width=True)

    st.download_button(
        "Download Benchmark Report (CSV)",
        data=bm_df.to_csv(index=False).encode("utf-8"),
        file_name="recsys_benchmark_report.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Public page entry point called by app.py
# ---------------------------------------------------------------------------

def render() -> None:
    """Render the Recommendation Systems & Association Mining Streamlit view."""
    st.header("Recommendation Systems & Association Mining")
    st.caption("Dataset-independent collaborative filtering, matrix factorization, association rules, and hybrid ranking.")

    if re_mod is None:
        st.error(
            "Could not import `engines.recsys_engine`. "
            "Ensure `engines/recsys_engine.py` and `engines/__init__.py` exist in your project root."
        )
        if _ENGINE_IMPORT_ERROR is not None:
            st.exception(_ENGINE_IMPORT_ERROR)
        return

    df, dataset_name = _ensure_dataset_loaded()
    if df is None or df.empty:
        return

    user_col, item_col, value_col, work_df = _render_sidebar_or_mapping(df)
    if work_df.empty:
        st.warning("No interactions remain after filtering. Relax your minimum interaction thresholds.")
        return
    if work_df[user_col].nunique() < 2 or work_df[item_col].nunique() < 2:
        st.warning("Select columns with at least 2 unique users and 2 unique items.")
        return

    # Initialize / invalidate cached recommendation artifacts if dataset or mapping changed
    sig = _dataset_signature(work_df, dataset_name, user_col, item_col, value_col)
    if st.session_state.get("recsys_sig") != sig:
        st.session_state["recsys_sig"] = sig
        st.session_state["recsys_trained_models"] = {}
        st.session_state["recsys_fit_times"] = {}
        st.session_state["recsys_last_recs"] = None
        st.session_state["recsys_assoc_itemsets"] = pd.DataFrame()
        st.session_state["recsys_assoc_rules"] = pd.DataFrame()
        st.session_state["recsys_assoc_meta"] = None
        st.session_state["recsys_benchmark_df"] = pd.DataFrame()

    tab_overview, tab_models, tab_assoc, tab_bench = st.tabs(
        [
            "Overview & Data",
            "Recommenders (CF / SVD / Hybrid)",
            "Association Rules (Apriori / FP-Growth)",
            "Benchmarking",
        ]
    )

    with tab_overview:
        _render_overview_tab(work_df, user_col, item_col, value_col, dataset_name)
    with tab_models:
        _render_models_tab(work_df, user_col, item_col, value_col)
    with tab_assoc:
        _render_association_tab(work_df, user_col, item_col)
    with tab_bench:
        _render_benchmark_tab(work_df, user_col, item_col, value_col)


if __name__ == "__main__":
    st.set_page_config(page_title="Recommendation Systems", layout="wide")
    render()
