from __future__ import annotations

import inspect
import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Optional XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGB = False

MODELS_DIR = Path("models")
LEAKAGE_HINTS = {
    "grade",
    "completed_%",
    "completed_pct",
    "final_grade",
    "final_score",
    "score",
    "certified",
    "certificate",
    "passed",
    "pass_fail",
    "completion",
}
ID_HINTS = {
    "userid_di",
    "course_id_di",
    "user_id",
    "userid",
    "student_id",
    "course_id",
    "courseid",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return cleaned.strip("_") or "model"


def _guess_column(columns: list[str], preferred: list[str], keywords: list[str]) -> str | None:
    for p in preferred:
        if p in columns:
            return p
    lower_map = {c.lower(): c for c in columns}
    for kw in keywords:
        for lc, orig in lower_map.items():
            if kw in lc:
                return orig
    return None


def _make_ohe(max_categories: int = 20, dense: bool = True) -> OneHotEncoder:
    params = inspect.signature(OneHotEncoder.__init__).parameters
    kwargs: dict[str, Any] = {"handle_unknown": "ignore"}
    if "sparse_output" in params:
        kwargs["sparse_output"] = not dense
    elif "sparse" in params:
        kwargs["sparse"] = not dense
    if max_categories > 0 and "max_categories" in params:
        kwargs["max_categories"] = max_categories
    return OneHotEncoder(**kwargs)


def _make_kmeans(n_clusters: int, random_state: int = 42) -> KMeans:
    params = inspect.signature(KMeans.__init__).parameters
    n_init: Any = "auto"
    try:
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
        # Trigger validation on older sklearn versions only at fit time if needed
        _ = km.n_init
        return km
    except Exception:
        n_init = 10
    if "n_init" in params:
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    return KMeans(n_clusters=n_clusters, random_state=random_state)


def _fit_kmeans_compat(X: np.ndarray, n_clusters: int, random_state: int = 42) -> KMeans:
    try:
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
        km.fit(X)
        return km
    except (ValueError, TypeError):
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        km.fit(X)
        return km


def _build_preprocessor(
    X_sample: pd.DataFrame,
    num_imputer: str = "median",
    scaler_name: str = "StandardScaler",
    max_categories: int = 20,
    dense: bool = True,
) -> ColumnTransformer:
    num_cols = X_sample.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_sample.columns if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy=num_imputer))]
        if scaler_name == "StandardScaler":
            num_steps.append(("scaler", StandardScaler()))
        elif scaler_name == "MinMaxScaler":
            num_steps.append(("scaler", MinMaxScaler()))
        elif scaler_name == "RobustScaler":
            num_steps.append(("scaler", RobustScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _make_ohe(max_categories=max_categories, dense=dense)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_dense_safe_preprocessor(
    X_train: pd.DataFrame,
    existing_prep: Any | None,
    max_categories: int = 20,
) -> ColumnTransformer:
    """Clone upstream preprocessor if sklearn-compatible and dense; otherwise build safely."""
    if existing_prep is not None and isinstance(existing_prep, ColumnTransformer):
        try:
            cloned = clone(existing_prep)
            # Ensure OneHotEncoder outputs dense arrays for GradientBoosting compatibility
            for _, trans, _ in cloned.transformers:
                if isinstance(trans, Pipeline):
                    for step_name, step_obj in trans.steps:
                        if isinstance(step_obj, OneHotEncoder):
                            params = inspect.signature(OneHotEncoder.__init__).parameters
                            if "sparse_output" in params:
                                step_obj.set_params(sparse_output=False)
                            elif "sparse" in params:
                                step_obj.set_params(sparse=False)
                            if max_categories > 0 and "max_categories" in params and getattr(step_obj, "max_categories", None) is None:
                                step_obj.set_params(max_categories=max_categories)
            return cloned
        except Exception:
            pass
    return _build_preprocessor(X_train, max_categories=max_categories, dense=True)


def _append_log(step: str, details: str) -> None:
    st.session_state.setdefault("cleaning_log", [])
    st.session_state["cleaning_log"].append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "step": step,
            "details": details,
        }
    )


def _get_classification_models(
    selected_names: list[str],
    random_state: int,
    balanced: bool,
    n_estimators: int,
) -> dict[str, Any]:
    cw = "balanced" if balanced else None
    catalog: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight=cw, random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, class_weight=cw, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=16,
            class_weight=cw,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=16,
            class_weight=cw,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=min(n_estimators, 200), random_state=random_state
        ),
    }
    if HAS_XGB and XGBClassifier is not None:
        catalog["XGBoost"] = XGBClassifier(
            n_estimators=min(n_estimators, 200),
            max_depth=6,
            learning_rate=0.08,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )

    models: dict[str, Any] = {}
    base_for_ensemble: list[tuple[str, Any]] = []
    for name in selected_names:
        if name in catalog:
            models[name] = catalog[name]
            base_for_ensemble.append((_safe_filename(name).lower(), clone(catalog[name])))

    if "Voting Ensemble (Soft)" in selected_names and len(base_for_ensemble) >= 2:
        models["Voting Ensemble (Soft)"] = VotingClassifier(
            estimators=[(n, clone(e)) for n, e in base_for_ensemble],
            voting="soft",
        )
    if "Stacking Ensemble" in selected_names and len(base_for_ensemble) >= 2:
        models["Stacking Ensemble"] = StackingClassifier(
            estimators=[(n, clone(e)) for n, e in base_for_ensemble],
            final_estimator=LogisticRegression(max_iter=1000, class_weight=cw),
            cv=3,
            n_jobs=-1,
        )
    return models


def _get_regression_models(
    selected_names: list[str],
    random_state: int,
    n_estimators: int,
) -> dict[str, Any]:
    catalog: dict[str, Any] = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=16,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=16,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=min(n_estimators, 200), random_state=random_state
        ),
    }
    if HAS_XGB and XGBRegressor is not None:
        catalog["XGBoost"] = XGBRegressor(
            n_estimators=min(n_estimators, 200),
            max_depth=6,
            learning_rate=0.08,
            n_jobs=-1,
            random_state=random_state,
        )

    models: dict[str, Any] = {}
    base_for_ensemble: list[tuple[str, Any]] = []
    for name in selected_names:
        if name in catalog:
            models[name] = catalog[name]
            base_for_ensemble.append((_safe_filename(name).lower(), clone(catalog[name])))

    if "Voting Ensemble" in selected_names and len(base_for_ensemble) >= 2:
        models["Voting Ensemble"] = VotingRegressor(
            estimators=[(n, clone(e)) for n, e in base_for_ensemble]
        )
    if "Stacking Ensemble" in selected_names and len(base_for_ensemble) >= 2:
        models["Stacking Ensemble"] = StackingRegressor(
            estimators=[(n, clone(e)) for n, e in base_for_ensemble],
            final_estimator=Ridge(alpha=1.0),
            cv=3,
            n_jobs=-1,
        )
    return models


def _extract_feature_names(fitted_pipe: Pipeline, fallback_cols: list[str]) -> list[str]:
    prep = fitted_pipe.named_steps.get("preprocessor")
    if prep is not None and hasattr(prep, "get_feature_names_out"):
        try:
            return [str(n) for n in prep.get_feature_names_out()]
        except Exception:
            pass
    return list(fallback_cols)


def _extract_importances(fitted_pipe: Pipeline, fallback_cols: list[str]) -> pd.DataFrame | None:
    model = fitted_pipe.named_steps.get("model")
    if model is None:
        return None
    vals: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if vals is None or vals.size == 0:
        return None
    names = _extract_feature_names(fitted_pipe, fallback_cols)
    if len(names) != len(vals):
        names = [f"f_{i}" for i in range(len(vals))]
    return (
        pd.DataFrame({"feature": names, "importance": vals})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _serialize_bundle(
    pipe: Any,
    model_name: str,
    task_type: str,
    target_col: str,
    feature_cols: list[str],
    metrics: dict[str, Any],
    label_classes: list[Any] | None,
    dataset_name: str,
) -> bytes:
    bundle = {
        "pipeline": pipe,
        "model_name": model_name,
        "task_type": task_type,
        "target_col": target_col,
        "feature_cols": list(feature_cols),
        "excluded_leakage_cols": st.session_state.get("excluded_leakage_cols", []),
        "metrics": metrics,
        "label_classes": label_classes,
        "dataset_name": dataset_name,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()


def _parse_loaded_artifact(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj
    return {
        "pipeline": obj,
        "model_name": type(obj).__name__,
        "task_type": "unknown",
        "target_col": "unknown",
        "feature_cols": [],
        "metrics": {},
        "label_classes": None,
        "saved_at": "",
    }


def _resolve_split_from_state_or_ui(df: pd.DataFrame) -> dict[str, Any] | None:
    """Use preprocessed split from views/eda_preprocess.py, or allow quick standalone setup."""
    has_upstream = all(
        st.session_state.get(k) is not None
        for k in ("X_train", "X_test", "y_train", "y_test", "target_col", "feature_cols")
    )

    source_choice = "Use split from EDA & Preprocessing"
    if has_upstream:
        source_choice = st.radio(
            "Data split source",
            [
                "Use split from EDA & Preprocessing",
                "Configure a new split right here",
            ],
            horizontal=True,
            key="ml_split_source",
        )
    else:
        st.info(
            "No split found from `views/eda_preprocess.py` yet — you can configure a "
            "leak-free split directly below (or run EDA & Preprocessing first)."
        )

    if has_upstream and source_choice == "Use split from EDA & Preprocessing":
        X_train = st.session_state["X_train"]
        X_test = st.session_state["X_test"]
        y_train = st.session_state["y_train"]
        y_test = st.session_state["y_test"]
        target_col = st.session_state["target_col"]
        feature_cols = list(st.session_state["feature_cols"])
        task_type = st.session_state.get("task_type")
        if task_type not in ("classification", "regression"):
            task_type = (
                "classification"
                if (not pd.api.types.is_numeric_dtype(y_train) or pd.Series(y_train).nunique() <= 10)
                else "regression"
            )
        st.caption(
            f"Loaded split → Target: **`{target_col}`** ({task_type}) | "
            f"Features: **{len(feature_cols)}** | "
            f"Train: **{len(X_train):,}** rows | Test: **{len(X_test):,}** rows"
        )
        excluded = st.session_state.get("excluded_leakage_cols", [])
        if excluded:
            st.caption("Auto-excluded leakage / ID cols: " + ", ".join(map(str, excluded)))
        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "target_col": target_col,
            "feature_cols": feature_cols,
            "task_type": task_type,
            "preprocessor": st.session_state.get("preprocessor"),
        }

    # Standalone dynamic split builder
    cols = df.columns.tolist()
    num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
    target_mode = st.radio(
        "Target source",
        ["Existing column", "Derive binary target from numeric column"],
        horizontal=True,
        key="ml_target_mode",
    )
    derived_src: str | None = None
    if target_mode == "Existing column":
        def_t = _guess_column(
            cols, ["explored", "viewed", "certified", "target", "label"], ["explored", "viewed", "certif", "target"]
        )
        target_col = st.selectbox(
            "Target column",
            options=cols,
            index=cols.index(def_t) if def_t in cols else 0,
            key="ml_standalone_target",
        )
        y_raw = df[target_col]
    else:
        if not num_cols_all:
            st.warning("No numeric columns available to derive a binary target.")
            return None
        def_src = _guess_column(num_cols_all, ["grade", "completed_%"], ["grade", "score", "complet"])
        derived_src = st.selectbox(
            "Numeric column to threshold",
            options=num_cols_all,
            index=num_cols_all.index(def_src) if def_src in num_cols_all else 0,
            key="ml_derived_src",
        )
        src_num = pd.to_numeric(df[derived_src], errors="coerce")
        default_thr = float(np.nanmedian(src_num)) if src_num.notna().any() else 0.5
        thr = st.number_input("Threshold (>= threshold → 1, else 0)", value=default_thr, key="ml_derived_thr")
        target_col = f"{derived_src}_ge_{thr:g}"
        y_raw = (src_num >= thr).astype("Int64").where(src_num.notna(), np.nan)

    auto_excl = {target_col}
    if derived_src:
        auto_excl.add(derived_src)
    for c in cols:
        lc = c.lower()
        if lc in LEAKAGE_HINTS or lc in ID_HINTS or any(k in lc for k in ("completed_%", "final_grade", "certified")):
            auto_excl.add(c)

    cand_feats = [c for c in cols if c != target_col]
    def_feats = [c for c in cand_feats if c not in auto_excl]
    if auto_excl & set(cols):
        st.warning("Leakage / ID guardrail excluded: " + ", ".join(sorted(auto_excl & set(cols))))

    feature_cols = st.multiselect(
        "Feature columns (X)",
        options=cand_feats,
        default=def_feats,
        key="ml_standalone_feats",
    )
    if not feature_cols:
        st.error("Please select at least one feature column.")
        return None

    inferred = (
        "classification"
        if (not pd.api.types.is_numeric_dtype(y_raw) or y_raw.dropna().nunique() <= 10)
        else "regression"
    )
    c1, c2, c3 = st.columns(3)
    task_type = c1.selectbox(
        "Task type",
        ["classification", "regression"],
        index=0 if inferred == "classification" else 1,
        key="ml_standalone_task",
    )
    test_size = c2.slider("Test ratio", 0.10, 0.40, 0.20, 0.05, key="ml_standalone_test_size")
    max_rows = int(
        c3.number_input(
            "Max rows (0 = all)",
            value=0 if len(df) <= 50_000 else 50_000,
            min_value=0,
            step=5_000,
            key="ml_standalone_max_rows",
        )
    )

    valid_mask = y_raw.notna()
    work_X = df.loc[valid_mask, feature_cols].copy()
    work_y = y_raw.loc[valid_mask].copy()
    if task_type == "classification" and str(work_y.dtype) == "Int64":
        work_y = work_y.astype(int)
    if max_rows > 0 and len(work_X) > max_rows:
        sample_idx = work_X.sample(n=max_rows, random_state=42).index
        work_X = work_X.loc[sample_idx]
        work_y = work_y.loc[sample_idx]

    if len(work_X) < 10:
        st.error("Not enough valid rows to split.")
        return None

    strat = None
    if task_type == "classification":
        vc = work_y.value_counts()
        if work_y.nunique() >= 2 and vc.min() >= 2:
            strat = work_y

    X_train, X_test, y_train, y_test = train_test_split(
        work_X, work_y, test_size=test_size, random_state=42, stratify=strat
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "task_type": task_type,
        "preprocessor": None,
    }


# ---------------------------------------------------------------------------
# Tab 1: Supervised ML & Ensembles
# ---------------------------------------------------------------------------
def _render_supervised_tab(df: pd.DataFrame, dataset_name: str) -> None:
    st.subheader("Supervised Modeling & Ensemble Comparison")
    split = _resolve_split_from_state_or_ui(df)
    if split is None:
        return

    task_type = split["task_type"]
    X_train: pd.DataFrame = split["X_train"]
    X_test: pd.DataFrame = split["X_test"]
    y_train_raw = split["y_train"]
    y_test_raw = split["y_test"]
    target_col = split["target_col"]
    feature_cols = split["feature_cols"]

    if task_type == "classification":
        model_options = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Gradient Boosting",
        ]
        if HAS_XGB:
            model_options.append("XGBoost")
        model_options += ["Voting Ensemble (Soft)", "Stacking Ensemble"]
        default_sel = ["Logistic Regression", "Random Forest", "Gradient Boosting", "Voting Ensemble (Soft)"]
    else:
        model_options = [
            "Ridge Regression",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Gradient Boosting",
        ]
        if HAS_XGB:
            model_options.append("XGBoost")
        model_options += ["Voting Ensemble", "Stacking Ensemble"]
        default_sel = ["Ridge Regression", "Random Forest", "Gradient Boosting", "Voting Ensemble"]

    selected_models = st.multiselect("Select models to train & compare", model_options, default=default_sel)

    c1, c2, c3, c4 = st.columns(4)
    n_estimators = int(c1.slider("n_estimators (trees)", 50, 400, 150, 50))
    random_state = int(c2.number_input("Random seed", value=42, step=1, key="ml_seed"))
    max_cats = int(c3.number_input("Max OHE categories/col", value=20, min_value=2, max_value=100, step=5))
    run_cv = c4.checkbox("Run 3-fold CV", value=False, help="Slower on large datasets, great for checking overfitting.")

    balanced = False
    if task_type == "classification":
        balanced = st.checkbox("Use class_weight='balanced' where supported", value=True)

    train_sample = st.number_input(
        "Max training rows for this run (0 = use all train rows)",
        value=0 if len(X_train) <= 40_000 else 40_000,
        min_value=0,
        step=5_000,
        help="Speeds up interactive comparisons on large datasets while keeping X_test untouched.",
    )

    if st.button("Train & Evaluate Selected Models", type="primary"):
        if not selected_models:
            st.warning("Select at least one model.")
            return

        # Optional subsampling of training split only
        if train_sample > 0 and len(X_train) > train_sample:
            sub_idx = X_train.sample(n=int(train_sample), random_state=random_state).index
            X_tr = X_train.loc[sub_idx].copy()
            y_tr_raw = y_train_raw.loc[sub_idx].copy()
        else:
            X_tr = X_train.copy()
            y_tr_raw = y_train_raw.copy()

        X_te = X_test.copy()
        y_te_raw = y_test_raw.copy()

        label_encoder: LabelEncoder | None = None
        label_classes: list[Any] | None = None
        if task_type == "classification":
            label_encoder = LabelEncoder()
            y_tr = label_encoder.fit_transform(y_tr_raw.astype(str) if y_tr_raw.dtype == object else y_tr_raw)
            known_mask = pd.Series(
                y_te_raw.astype(str) if y_tr_raw.dtype == object else y_te_raw, index=y_te_raw.index
            ).isin(label_encoder.classes_)
            if not known_mask.all():
                X_te = X_te.loc[known_mask]
                y_te_raw = y_te_raw.loc[known_mask]
            y_te = label_encoder.transform(y_te_raw.astype(str) if y_tr_raw.dtype == object else y_te_raw)
            label_classes = label_encoder.classes_.tolist()
            models = _get_classification_models(selected_models, random_state, balanced, n_estimators)
        else:
            y_tr = pd.to_numeric(y_tr_raw, errors="coerce").values
            y_te = pd.to_numeric(y_te_raw, errors="coerce").values
            models = _get_regression_models(selected_models, random_state, n_estimators)

        if not models:
            st.error("No runnable models matched your selection (ensembles require at least 2 base models).")
            return

        # Keep shared session_state keys synchronized
        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train_raw
        st.session_state["y_test"] = y_test_raw
        st.session_state["target_col"] = target_col
        st.session_state["feature_cols"] = feature_cols
        st.session_state["task_type"] = task_type

        ml_results: dict[str, dict[str, Any]] = {}
        trained_pipes: dict[str, Pipeline] = {}
        eval_payload: dict[str, dict[str, Any]] = {}

        progress = st.progress(0.0, text="Training models...")
        total = len(models)

        for idx, (name, estimator) in enumerate(models.items(), start=1):
            progress.progress((idx - 1) / total, text=f"Training {name} ({idx}/{total})...")
            prep = _build_dense_safe_preprocessor(X_tr, split.get("preprocessor"), max_categories=max_cats)
            pipe = Pipeline([("preprocessor", prep), ("model", estimator)])
            try:
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_te)

                if task_type == "classification":
                    metrics: dict[str, Any] = {
                        "Accuracy": float(accuracy_score(y_te, preds)),
                        "Precision (weighted)": float(precision_score(y_te, preds, average="weighted", zero_division=0)),
                        "Recall (weighted)": float(recall_score(y_te, preds, average="weighted", zero_division=0)),
                        "F1 (weighted)": float(f1_score(y_te, preds, average="weighted", zero_division=0)),
                        "F1 (macro)": float(f1_score(y_te, preds, average="macro", zero_division=0)),
                    }
                    scores = None
                    if hasattr(pipe, "predict_proba"):
                        probs = pipe.predict_proba(X_te)
                        if len(label_classes or []) == 2:
                            scores = probs[:, 1]
                            metrics["ROC-AUC"] = float(roc_auc_score(y_te, scores))
                        elif probs.shape[1] == len(label_classes or []):
                            try:
                                metrics["ROC-AUC"] = float(
                                    roc_auc_score(y_te, probs, multi_class="ovr", average="weighted")
                                )
                            except Exception:
                                metrics["ROC-AUC"] = np.nan
                    elif hasattr(pipe, "decision_function") and len(label_classes or []) == 2:
                        scores = pipe.decision_function(X_te)
                        metrics["ROC-AUC"] = float(roc_auc_score(y_te, scores))
                    else:
                        metrics["ROC-AUC"] = np.nan

                    if run_cv:
                        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
                        cv_scores = cross_val_score(
                            clone(pipe), X_tr, y_tr, cv=cv, scoring="f1_weighted", n_jobs=-1
                        )
                        metrics["CV F1 (mean)"] = float(cv_scores.mean())
                else:
                    rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
                    metrics = {
                        "R2": float(r2_score(y_te, preds)),
                        "RMSE": rmse,
                        "MAE": float(mean_absolute_error(y_te, preds)),
                    }
                    scores = None
                    if run_cv:
                        cv_scores = cross_val_score(
                            clone(pipe), X_tr, y_tr, cv=3, scoring="r2", n_jobs=-1
                        )
                        metrics["CV R2 (mean)"] = float(cv_scores.mean())

                ml_results[name] = metrics
                trained_pipes[name] = pipe
                eval_payload[name] = {
                    "y_true": y_te,
                    "y_pred": preds,
                    "y_score": scores,
                    "label_classes": label_classes,
                }
            except Exception as exc:
                st.warning(f"Skipped **{name}**: {exc}")

        progress.progress(1.0, text="Done!")

        if not ml_results:
            st.error("All selected models failed to train. Check feature dtypes and target values.")
            return

        sort_metric = "F1 (weighted)" if task_type == "classification" else "R2"
        best_name = max(ml_results.keys(), key=lambda m: ml_results[m].get(sort_metric, -np.inf))

        st.session_state["ml_results"] = ml_results
        st.session_state["trained_pipes"] = trained_pipes
        st.session_state["ml_eval_payload"] = eval_payload
        st.session_state["ml_meta"] = {
            "task_type": task_type,
            "target_col": target_col,
            "feature_cols": feature_cols,
            "label_classes": label_classes,
            "best_model_name": best_name,
            "sort_metric": sort_metric,
            "dataset_name": dataset_name,
        }
        _append_log(
            "Train ML Models",
            f"Target={target_col} ({task_type}) | trained={len(ml_results)} | best={best_name} "
            f"({sort_metric}={ml_results[best_name][sort_metric]:.4f})",
        )
        st.success(f"Trained **{len(ml_results)}** model(s). Best by {sort_metric}: **{best_name}**.")

    # Render stored results
    ml_results = st.session_state.get("ml_results", {})
    trained_pipes = st.session_state.get("trained_pipes", {})
    ml_meta = st.session_state.get("ml_meta", {})
    eval_payload = st.session_state.get("ml_eval_payload", {})

    if not ml_results or not trained_pipes:
        st.info("Choose your models and click **Train & Evaluate Selected Models**.")
        return

    sort_metric = ml_meta.get("sort_metric", "F1 (weighted)" if task_type == "classification" else "R2")
    results_df = pd.DataFrame.from_dict(ml_results, orient="index").reset_index().rename(columns={"index": "Model"})
    if sort_metric in results_df.columns:
        results_df = results_df.sort_values(sort_metric, ascending=False).reset_index(drop=True)

    st.markdown("**Model Comparison Leaderboard**")
    num_cols_fmt = {c: "{:.4f}" for c in results_df.columns if c != "Model"}
    st.dataframe(results_df.style.format(num_cols_fmt, na_rep="—"), use_container_width=True)

    # Bar chart comparison
    if sort_metric in results_df.columns:
        fig, ax = plt.subplots(figsize=(8, max(3.2, 0.45 * len(results_df))))
        plot_df = results_df.iloc[::-1]
        ax.barh(plot_df["Model"], plot_df[sort_metric])
        ax.set_xlabel(sort_metric)
        ax.set_title(f"Model Comparison by {sort_metric}")
        for i, v in enumerate(plot_df[sort_metric]):
            ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Diagnostics for chosen model
    st.markdown("**Model Diagnostics & Export**")
    best_default = ml_meta.get("best_model_name", results_df["Model"].iloc[0])
    model_names = results_df["Model"].tolist()
    inspect_name = st.selectbox(
        "Inspect model",
        options=model_names,
        index=model_names.index(best_default) if best_default in model_names else 0,
        key="ml_inspect_model",
    )
    pipe = trained_pipes[inspect_name]
    payload = eval_payload.get(inspect_name, {})

    if ml_meta.get("task_type") == "classification" and payload:
        col_l, col_r = st.columns(2)
        with col_l:
            cm = confusion_matrix(payload["y_true"], payload["y_pred"])
            fig, ax = plt.subplots(figsize=(4.8, 4.0))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=payload.get("label_classes") or None,
            )
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"Confusion Matrix — {inspect_name}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            if payload.get("y_score") is not None and len(payload.get("label_classes") or []) == 2:
                fpr, tpr, _ = roc_curve(payload["y_true"], payload["y_score"])
                auc_val = ml_results[inspect_name].get("ROC-AUC", np.nan)
                fig, ax = plt.subplots(figsize=(4.8, 4.0))
                ax.plot(fpr, tpr, label=f"AUC = {auc_val:.4f}")
                ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title(f"ROC Curve — {inspect_name}")
                ax.legend(loc="lower right")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("ROC curve is displayed for binary classifiers with probability/score outputs.")
    elif ml_meta.get("task_type") == "regression" and payload:
        col_l, col_r = st.columns(2)
        yt, yp = np.asarray(payload["y_true"]), np.asarray(payload["y_pred"])
        with col_l:
            fig, ax = plt.subplots(figsize=(4.8, 4.0))
            ax.scatter(yt, yp, alpha=0.35, s=12)
            lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
            ax.plot(lims, lims, "r--")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title(f"Actual vs Predicted — {inspect_name}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            fig, ax = plt.subplots(figsize=(4.8, 4.0))
            ax.hist(yt - yp, bins=35, edgecolor="white")
            ax.set_xlabel("Residual (Actual − Predicted)")
            ax.set_title("Residual Distribution")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # Feature importances
    imp_df = _extract_importances(pipe, ml_meta.get("feature_cols", []))
    if imp_df is not None and not imp_df.empty:
        top_n = imp_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.3 * len(top_n))))
        ax.barh(top_n["feature"], top_n["importance"])
        ax.set_title(f"Top Feature Importances — {inspect_name}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Save / Download bundle
    bundle_bytes = _serialize_bundle(
        pipe=pipe,
        model_name=inspect_name,
        task_type=ml_meta.get("task_type", task_type),
        target_col=ml_meta.get("target_col", target_col),
        feature_cols=ml_meta.get("feature_cols", feature_cols),
        metrics=ml_results[inspect_name],
        label_classes=ml_meta.get("label_classes"),
        dataset_name=dataset_name,
    )
    out_filename = f"{_safe_filename(inspect_name)}_{_safe_filename(ml_meta.get('target_col', target_col))}.joblib"
    s1, s2 = st.columns(2)
    s1.download_button(
        f"Download {out_filename}",
        data=bundle_bytes,
        file_name=out_filename,
        mime="application/octet-stream",
        use_container_width=True,
    )
    if s2.button(f"Save to models/{out_filename}", use_container_width=True):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = MODELS_DIR / out_filename
        save_path.write_bytes(bundle_bytes)
        st.success(f"Saved bundle to `{save_path}`.")


# ---------------------------------------------------------------------------
# Tab 2: Clustering
# ---------------------------------------------------------------------------
def _render_clustering_tab(df: pd.DataFrame) -> None:
    st.subheader("Unsupervised Clustering (Student Segmentation)")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        st.warning("Need at least 2 numeric columns for clustering.")
        return

    default_clust = [c for c in num_cols if c.lower() not in ID_HINTS and c.lower() not in LEAKAGE_HINTS][:8]
    if len(default_clust) < 2:
        default_clust = num_cols[: min(6, len(num_cols))]

    clust_cols = st.multiselect("Numeric features for clustering", num_cols, default=default_clust)
    if len(clust_cols) < 2:
        st.info("Select at least 2 numeric columns.")
        return

    c1, c2, c3, c4 = st.columns(4)
    algo = c1.selectbox("Algorithm", ["KMeans", "MiniBatchKMeans", "AgglomerativeClustering"])
    n_clusters = int(c2.slider("Number of clusters (K)", 2, 10, 4))
    scaler_name = c3.selectbox("Scaler", ["StandardScaler", "RobustScaler", "MinMaxScaler"], key="clust_scaler")
    sample_cap = int(c4.number_input("Max rows (0 = all)", value=min(len(df), 15_000), min_value=0, step=2_500))

    if algo == "AgglomerativeClustering" and (sample_cap == 0 or sample_cap > 4_000):
        st.caption("Note: AgglomerativeClustering automatically caps at 3,000 rows for memory safety.")

    if st.button("Run Clustering & Silhouette Analysis", type="primary"):
        work = df[clust_cols].copy()
        if sample_cap > 0 and len(work) > sample_cap:
            work = work.sample(n=sample_cap, random_state=42)
        if algo == "AgglomerativeClustering" and len(work) > 3_000:
            work = work.sample(n=3_000, random_state=42)

        imputer = SimpleImputer(strategy="median")
        scaler = (
            RobustScaler()
            if scaler_name == "RobustScaler"
            else MinMaxScaler() if scaler_name == "MinMaxScaler" else StandardScaler()
        )
        X_scaled = scaler.fit_transform(imputer.fit_transform(work))

        # Elbow & Silhouette sweep (sampled to 3,000 rows for speed)
        sil_idx = np.random.default_rng(42).choice(
            len(X_scaled), size=min(len(X_scaled), 3_000), replace=False
        )
        X_sil = X_scaled[sil_idx]
        ks = list(range(2, min(9, max(3, len(X_sil) // 10))))
        inertias, sil_scores = [], []
        for k in ks:
            km_tmp = _fit_kmeans_compat(X_sil, n_clusters=k, random_state=42)
            inertias.append(float(km_tmp.inertia_))
            sil_scores.append(float(silhouette_score(X_sil, km_tmp.labels_)))

        if algo == "KMeans":
            model = _fit_kmeans_compat(X_scaled, n_clusters=n_clusters, random_state=42)
            labels = model.labels_
        elif algo == "MiniBatchKMeans":
            model = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=512)
            labels = model.fit_predict(X_scaled)
        else:
            model = AgglomerativeClustering(n_clusters=n_clusters)
            labels = model.fit_predict(X_scaled)

        chosen_sil = (
            float(silhouette_score(X_scaled[sil_idx], labels[sil_idx]))
            if len(np.unique(labels[sil_idx])) > 1
            else np.nan
        )

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        profile = work.copy()
        profile["cluster"] = labels

        st.session_state["clustering_results"] = {
            "algo": algo,
            "n_clusters": n_clusters,
            "chosen_sil": chosen_sil,
            "ks": ks,
            "inertias": inertias,
            "sil_scores": sil_scores,
            "coords": coords,
            "var_ratio": pca.explained_variance_ratio_.tolist(),
            "labels": labels,
            "profile_df": profile.groupby("cluster")[clust_cols].mean().round(3),
            "sizes": pd.Series(labels).value_counts().sort_index().rename("count").to_frame(),
            "clustered_index": work.index.tolist(),
        }

    cres = st.session_state.get("clustering_results")
    if not cres:
        return

    st.success(
        f"**{cres['algo']}** (K={cres['n_clusters']}) | "
        f"Silhouette score (sample): **{cres['chosen_sil']:.4f}**"
    )

    p1, p2 = st.columns(2)
    with p1:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(cres["ks"], cres["inertias"], marker="o")
        ax.set_xlabel("K")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow Method (KMeans)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with p2:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(cres["ks"], cres["sil_scores"], marker="o", color="tab:green")
        ax.set_xlabel("K")
        ax.set_ylabel("Silhouette Score")
        ax.set_title("Silhouette Sweep")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # PCA 2D scatter
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    coords = cres["coords"]
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=cres["labels"], cmap="tab10", alpha=0.55, s=14)
    vr = cres["var_ratio"]
    ax.set_xlabel(f"PC1 ({100.0 * vr[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100.0 * vr[1]:.1f}% var)")
    ax.set_title(f"PCA 2D Projection — {cres['algo']} (K={cres['n_clusters']})")
    fig.colorbar(sc, ax=ax, label="Cluster")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Cluster Sizes & Feature Means**")
    c_l, c_r = st.columns([1, 3])
    c_l.dataframe(cres["sizes"], use_container_width=True)
    c_r.dataframe(cres["profile_df"], use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 3: Live Predictions & Saved .joblib Models
# ---------------------------------------------------------------------------
def _render_predict_tab(df: pd.DataFrame) -> None:
    st.subheader("Live Predictions & Saved `.joblib` Models")

    source_options = []
    if st.session_state.get("trained_pipes"):
        source_options.append("In-session trained model")
    disk_files = sorted(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []
    if disk_files:
        source_options.append("Load from models/ folder")
    source_options.append("Upload a .joblib file")

    src = st.radio("Model source", source_options, horizontal=True)
    bundle: dict[str, Any] | None = None

    if src == "In-session trained model":
        pipes = st.session_state["trained_pipes"]
        meta = st.session_state.get("ml_meta", {})
        chosen_name = st.selectbox("Select trained model", list(pipes.keys()))
        bundle = {
            "pipeline": pipes[chosen_name],
            "model_name": chosen_name,
            "task_type": meta.get("task_type", "unknown"),
            "target_col": meta.get("target_col", "unknown"),
            "feature_cols": meta.get("feature_cols", []),
            "metrics": st.session_state.get("ml_results", {}).get(chosen_name, {}),
            "label_classes": meta.get("label_classes"),
        }
    elif src == "Load from models/ folder":
        chosen_path = st.selectbox("Select .joblib file", disk_files, format_func=lambda p: p.name)
        try:
            bundle = _parse_loaded_artifact(joblib.load(chosen_path))
        except Exception as exc:
            st.error(f"Could not load `{chosen_path.name}`: {exc}")
            return
    else:
        uploaded = st.file_uploader("Upload .joblib pipeline or bundle", type=["joblib", "pkl"])
        if uploaded is None:
            st.info("Upload a `.joblib` model saved by this page or `03_ML_Ensemble_Analysis.ipynb`.")
            return
        try:
            bundle = _parse_loaded_artifact(joblib.load(uploaded))
        except Exception as exc:
            st.error(f"Could not load uploaded model: {exc}")
            return

    if bundle is None:
        return

    pipe = bundle["pipeline"]
    feat_cols: list[str] = list(bundle.get("feature_cols") or [])
    label_classes = bundle.get("label_classes")

    m1, m2, m3 = st.columns(3)
    m1.metric("Model", str(bundle.get("model_name", "Model")))
    m2.metric("Target", str(bundle.get("target_col", "unknown")))
    m3.metric("Task", str(bundle.get("task_type", "unknown")))
    if bundle.get("metrics"):
        with st.expander("Saved evaluation metrics"):
            st.json(bundle["metrics"])

    if not feat_cols:
        st.warning("This bare pipeline has no stored `feature_cols` list. Use a batch CSV matching training columns.")
    else:
        mode = st.radio("Prediction mode", ["Single record", "Batch CSV"], horizontal=True)
        if mode == "Single record":
            input_data: dict[str, Any] = {}
            grid = st.columns(3)
            for idx, col in enumerate(feat_cols):
                box = grid[idx % 3]
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    med = float(s.median()) if not s.empty else 0.0
                    input_data[col] = box.number_input(col, value=med, key=f"pred_{col}")
                elif col in df.columns:
                    opts = sorted(df[col].dropna().astype(str).unique().tolist())[:200]
                    if opts:
                        input_data[col] = box.selectbox(col, options=opts, key=f"pred_{col}")
                    else:
                        input_data[col] = box.text_input(col, value="", key=f"pred_{col}")
                else:
                    input_data[col] = box.text_input(col, value="", key=f"pred_{col}")

            if st.button("Predict Single Record", type="primary"):
                row_df = pd.DataFrame([input_data])
                try:
                    raw_pred = pipe.predict(row_df)[0]
                    display_pred = (
                        label_classes[int(raw_pred)]
                        if label_classes and isinstance(raw_pred, (int, np.integer)) and int(raw_pred) < len(label_classes)
                        else raw_pred
                    )
                    st.success(f"Predicted **{bundle.get('target_col', 'target')}**: `{display_pred}`")
                    if hasattr(pipe, "predict_proba"):
                        probs = pipe.predict_proba(row_df)[0]
                        cls_names = label_classes if label_classes and len(label_classes) == len(probs) else list(range(len(probs)))
                        prob_df = pd.DataFrame({"class": cls_names, "probability": probs.round(4)})
                        st.dataframe(prob_df, use_container_width=True)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
            return

    # Batch CSV mode
    batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="batch_pred_csv")
    if batch_file is not None:
        batch_df = pd.read_csv(batch_file)
        st.write(f"Loaded batch shape: `{batch_df.shape[0]:,} × {batch_df.shape[1]:,}`")
        if st.button("Run Batch Prediction", type="primary"):
            try:
                X_batch = batch_df[feat_cols] if feat_cols and set(feat_cols).issubset(batch_df.columns) else batch_df
                preds = pipe.predict(X_batch)
                if label_classes and len(preds) > 0 and np.issubdtype(np.asarray(preds).dtype, np.integer):
                    pred_out = [label_classes[int(p)] if int(p) < len(label_classes) else p for p in preds]
                else:
                    pred_out = preds
                out_df = batch_df.copy()
                out_df["prediction"] = pred_out
                if hasattr(pipe, "predict_proba"):
                    probs = pipe.predict_proba(X_batch)
                    if probs.shape[1] == 2:
                        out_df["prob_positive"] = probs[:, 1].round(4)
                    else:
                        out_df["confidence"] = probs.max(axis=1).round(4)
                st.dataframe(out_df.head(50), use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")


# ---------------------------------------------------------------------------
# Entry point called by app.py -> render_view_module()
# ---------------------------------------------------------------------------
def render() -> None:
    st.title("Machine Learning, Ensembles & Clustering")
    df = st.session_state.get("df")
    dataset_name = st.session_state.get("dataset_name", "Dataset")

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        st.warning("No dataset loaded yet. Please upload or select a dataset from the Home page.")
        return

    st.caption(
        f"Active dataset: **{dataset_name}** ({df.shape[0]:,} rows × {df.shape[1]:,} columns) "
        f"| XGBoost available: **{'Yes' if HAS_XGB else 'No'}**"
    )

    tab_ml, tab_clust, tab_pred = st.tabs(
        ["1. Supervised & Ensembles", "2. Clustering", "3. Live Predict & .joblib Models"]
    )
    with tab_ml:
        _render_supervised_tab(df, dataset_name)
    with tab_clust:
        _render_clustering_tab(df)
    with tab_pred:
        _render_predict_tab(df)


if __name__ == "__main__":
    render()
