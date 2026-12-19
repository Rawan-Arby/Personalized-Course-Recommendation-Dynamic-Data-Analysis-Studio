"""
03_recsys_engine.py
===================
Modular Recommendation & Frequent Pattern Mining Engine.
Includes zero-external-dependency (pure Python + NumPy/SciPy) implementations AND
optional mlxtend integration for Association Rule Mining.

Components:
1. Association Rule Mining:
   - build_user_transactions(df, user_col, item_col, min_items=2)
   - apriori_mine(transactions, min_support=0.05, min_confidence=0.3, min_lift=1.0, max_len=4)
   - fpgrowth_mine(transactions, min_support=0.05, min_confidence=0.3, min_lift=1.0, max_len=4)
   - extract_association_rules(frequent_itemsets, n_transactions, min_confidence=0.3, min_lift=1.0)
   - compare_apriori_vs_fpgrowth(transactions, min_support=0.05, ...)

2. Collaborative Filtering & Hybrid Recommenders:
   - build_interaction_matrix(df, user_col, item_col, value_col=None)
   - PopularityRecommender
   - ItemBasedCF (supports cosine, iuf_cosine, jaccard)
   - UserBasedCF (supports cosine, iuf_cosine)
   - SVDRecommender (TruncatedSVD latent factors)
   - AssociationRuleRecommender (uses mined rules for next-course recommendation)
   - HybridRecommender (weighted blend with smooth cold-start fallback)

3. Evaluation:
   - leave_one_out_split(df, user_col, item_col, time_col=None, seed=42)
   - evaluate_recommender(model, train_df, test_pairs, user_col, item_col, k=5)
   - benchmark_models(train_df, test_pairs, user_col, item_col, k=5)
"""

from __future__ import annotations

import itertools
import math
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

try:
    from mlxtend.frequent_patterns import apriori as mlx_apriori
    from mlxtend.frequent_patterns import fpgrowth as mlx_fpgrowth
    from mlxtend.preprocessing import TransactionEncoder
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False


# =====================================================================
# 1. TRANSACTIONS & ASSOCIATION RULE MINING (APRIORI & FP-GROWTH)
# =====================================================================

def build_user_transactions(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    item_col: str = "course_id_DI",
    min_items: int = 1,
) -> List[List[str]]:
    """Group user-item interactions into deduplicated transaction baskets."""
    clean = df[[user_col, item_col]].dropna()
    grouped = clean.groupby(user_col)[item_col].apply(lambda s: sorted(set(s.astype(str))))
    return [items for items in grouped.tolist() if len(items) >= min_items]


def extract_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = 0.25,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """
    Generate association rules (antecedents -> consequents) with
    support, confidence, lift, leverage, and conviction.
    `frequent_itemsets` must contain columns: ['itemsets', 'support'].
    """
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=[
            "antecedents", "consequents", "antecedent_support",
            "consequent_support", "support", "confidence", "lift",
            "leverage", "conviction",
        ])

    sup_map: Dict[frozenset, float] = {
        frozenset(row["itemsets"]): float(row["support"])
        for _, row in frequent_itemsets.iterrows()
    }

    rules = []
    for itemset, sup_xy in sup_map.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ant in itertools.combinations(itemset, r):
                ant_fs = frozenset(ant)
                con_fs = itemset - ant_fs
                sup_x = sup_map.get(ant_fs)
                sup_y = sup_map.get(con_fs)
                if not sup_x or not sup_y:
                    continue
                conf = sup_xy / sup_x
                if conf + 1e-12 < min_confidence:
                    continue
                lift = conf / sup_y
                if lift + 1e-12 < min_lift:
                    continue
                leverage = sup_xy - (sup_x * sup_y)
                conviction = (1.0 - sup_y) / (1.0 - conf) if conf < 1.0 else float("inf")
                rules.append({
                    "antecedents": tuple(sorted(ant_fs)),
                    "consequents": tuple(sorted(con_fs)),
                    "antecedent_support": round(sup_x, 6),
                    "consequent_support": round(sup_y, 6),
                    "support": round(sup_xy, 6),
                    "confidence": round(conf, 6),
                    "lift": round(lift, 6),
                    "leverage": round(leverage, 6),
                    "conviction": round(conviction, 6) if math.isfinite(conviction) else float("inf"),
                })

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    return rules_df


def _builtin_apriori(
    transactions: Sequence[Sequence[str]],
    min_support: float,
    max_len: Optional[int] = 4,
) -> pd.DataFrame:
    """Exact pure-Python level-wise Apriori with downward-closure pruning."""
    tx_sets = [frozenset(t) for t in transactions if t]
    n_tx = len(tx_sets)
    if n_tx == 0:
        return pd.DataFrame(columns=["itemsets", "support", "length"])

    min_count = max(1, int(math.ceil(min_support * n_tx - 1e-12)))

    # Level 1
    counts_1: Counter = Counter()
    for t in tx_sets:
        for item in t:
            counts_1[item] += 1
    freq_prev: Dict[frozenset, int] = {
        frozenset([item]): cnt for item, cnt in counts_1.items() if cnt >= min_count
    }
    all_freq: Dict[frozenset, int] = dict(freq_prev)

    k = 2
    while freq_prev and (max_len is None or k <= max_len):
        prev_keys = sorted(freq_prev.keys(), key=lambda fs: sorted(fs))
        prev_set = set(prev_keys)
        candidates: Set[frozenset] = set()
        for i in range(len(prev_keys)):
            for j in range(i + 1, len(prev_keys)):
                union = prev_keys[i] | prev_keys[j]
                if len(union) == k:
                    # Apriori downward-closure pruning: all (k-1)-subsets must be frequent
                    if all(frozenset(sub) in prev_set for sub in itertools.combinations(union, k - 1)):
                        candidates.add(union)
        if not candidates:
            break
        cand_counts: Counter = Counter()
        for t in tx_sets:
            if len(t) < k:
                continue
            for c in candidates:
                if c.issubset(t):
                    cand_counts[c] += 1
        freq_prev = {c: cnt for c, cnt in cand_counts.items() if cnt >= min_count}
        all_freq.update(freq_prev)
        k += 1

    rows = [
        {"itemsets": tuple(sorted(fs)), "support": cnt / n_tx, "length": len(fs)}
        for fs, cnt in all_freq.items()
    ]
    res = pd.DataFrame(rows, columns=["itemsets", "support", "length"])
    if not res.empty:
        res = res.sort_values(["support", "length"], ascending=[False, True]).reset_index(drop=True)
    return res


class _FPNode:
    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: Optional[str], count: int, parent: Optional["_FPNode"]):
        self.item = item
        self.count = count
        self.parent = parent
        self.children: Dict[str, _FPNode] = {}
        self.node_link: Optional[_FPNode] = None


def _build_fptree(
    weighted_transactions: List[Tuple[List[str], int]],
    min_count: int,
) -> Tuple[Optional[_FPNode], Dict[str, Tuple[int, _FPNode]]]:
    item_counts: Counter = Counter()
    for tx, weight in weighted_transactions:
        for item in tx:
            item_counts[item] += weight
    item_counts = {k: v for k, v in item_counts.items() if v >= min_count}
    if not item_counts:
        return None, {}

    header: Dict[str, Tuple[int, Optional[_FPNode]]] = {
        item: [cnt, None] for item, cnt in item_counts.items()  # type: ignore
    }
    root = _FPNode(None, 0, None)

    for tx, weight in weighted_transactions:
        filtered = [item for item in tx if item in item_counts]
        filtered.sort(key=lambda x: (-item_counts[x], x))
        curr = root
        for item in filtered:
            if item in curr.children:
                curr.children[item].count += weight
                curr = curr.children[item]
            else:
                new_node = _FPNode(item, weight, curr)
                curr.children[item] = new_node
                if header[item][1] is None:
                    header[item][1] = new_node
                else:
                    link = header[item][1]
                    while link.node_link is not None:
                        link = link.node_link
                    link.node_link = new_node
                curr = new_node
    return root, header  # type: ignore


def _mine_fptree(
    header: Dict[str, Tuple[int, _FPNode]],
    min_count: int,
    prefix: Tuple[str, ...],
    freq_out: Dict[frozenset, int],
    max_len: Optional[int],
) -> None:
    sorted_items = sorted(header.items(), key=lambda kv: (kv[1][0], kv[0]))
    for item, (support_cnt, node_ptr) in sorted_items:
        new_pattern = prefix + (item,)
        if max_len is not None and len(new_pattern) > max_len:
            continue
        freq_out[frozenset(new_pattern)] = support_cnt
        if max_len is not None and len(new_pattern) == max_len:
            continue

        # Collect conditional pattern base
        cond_txs: List[Tuple[List[str], int]] = []
        node = node_ptr
        while node is not None:
            path: List[str] = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                cond_txs.append((path, node.count))
            node = node.node_link

        if cond_txs:
            _, cond_header = _build_fptree(cond_txs, min_count)
            if cond_header:
                _mine_fptree(cond_header, min_count, new_pattern, freq_out, max_len)


def _builtin_fpgrowth(
    transactions: Sequence[Sequence[str]],
    min_support: float,
    max_len: Optional[int] = 4,
) -> pd.DataFrame:
    """Exact pure-Python FP-Growth using conditional FP-trees (2 database scans)."""
    tx_sets = [sorted(set(t)) for t in transactions if t]
    n_tx = len(tx_sets)
    if n_tx == 0:
        return pd.DataFrame(columns=["itemsets", "support", "length"])

    min_count = max(1, int(math.ceil(min_support * n_tx - 1e-12)))
    weighted = [(t, 1) for t in tx_sets]
    _, header = _build_fptree(weighted, min_count)
    freq_out: Dict[frozenset, int] = {}
    if header:
        _mine_fptree(header, min_count, (), freq_out, max_len)

    rows = [
        {"itemsets": tuple(sorted(fs)), "support": cnt / n_tx, "length": len(fs)}
        for fs, cnt in freq_out.items()
    ]
    res = pd.DataFrame(rows, columns=["itemsets", "support", "length"])
    if not res.empty:
        res = res.sort_values(["support", "length"], ascending=[False, True]).reset_index(drop=True)
    return res


def apriori_mine(
    transactions: Sequence[Sequence[str]],
    min_support: float = 0.05,
    min_confidence: float = 0.25,
    min_lift: float = 1.0,
    max_len: Optional[int] = 4,
    backend: Literal["auto", "mlxtend", "builtin"] = "builtin",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Apriori and return (frequent_itemsets_df, association_rules_df)."""
    use_mlx = (backend == "mlxtend") or (backend == "auto" and HAS_MLXTEND)
    if use_mlx and HAS_MLXTEND:
        te = TransactionEncoder()
        arr = te.fit(transactions).transform(transactions)
        ohe = pd.DataFrame(arr, columns=te.columns_)
        fi = mlx_apriori(ohe, min_support=min_support, use_colnames=True, max_len=max_len)
        fi["itemsets"] = fi["itemsets"].apply(lambda s: tuple(sorted(s)))
        fi["length"] = fi["itemsets"].apply(len)
    else:
        fi = _builtin_apriori(transactions, min_support=min_support, max_len=max_len)
    rules = extract_association_rules(fi, min_confidence=min_confidence, min_lift=min_lift)
    return fi, rules


def fpgrowth_mine(
    transactions: Sequence[Sequence[str]],
    min_support: float = 0.05,
    min_confidence: float = 0.25,
    min_lift: float = 1.0,
    max_len: Optional[int] = 4,
    backend: Literal["auto", "mlxtend", "builtin"] = "builtin",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run FP-Growth and return (frequent_itemsets_df, association_rules_df)."""
    use_mlx = (backend == "mlxtend") or (backend == "auto" and HAS_MLXTEND)
    if use_mlx and HAS_MLXTEND:
        te = TransactionEncoder()
        arr = te.fit(transactions).transform(transactions)
        ohe = pd.DataFrame(arr, columns=te.columns_)
        fi = mlx_fpgrowth(ohe, min_support=min_support, use_colnames=True, max_len=max_len)
        fi["itemsets"] = fi["itemsets"].apply(lambda s: tuple(sorted(s)))
        fi["length"] = fi["itemsets"].apply(len)
    else:
        fi = _builtin_fpgrowth(transactions, min_support=min_support, max_len=max_len)
    rules = extract_association_rules(fi, min_confidence=min_confidence, min_lift=min_lift)
    return fi, rules


def compare_apriori_vs_fpgrowth(
    transactions: Sequence[Sequence[str]],
    min_support: float = 0.05,
    min_confidence: float = 0.25,
    min_lift: float = 1.0,
    max_len: Optional[int] = 4,
    backend: Literal["auto", "mlxtend", "builtin"] = "builtin",
) -> pd.DataFrame:
    """Benchmark Apriori vs FP-Growth runtime and verify identical itemset counts."""
    t0 = time.perf_counter()
    fi_ap, r_ap = apriori_mine(transactions, min_support, min_confidence, min_lift, max_len, backend)
    t_ap = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    fi_fp, r_fp = fpgrowth_mine(transactions, min_support, min_confidence, min_lift, max_len, backend)
    t_fp = (time.perf_counter() - t0) * 1000.0

    set_ap = set(fi_ap["itemsets"]) if not fi_ap.empty else set()
    set_fp = set(fi_fp["itemsets"]) if not fi_fp.empty else set()

    return pd.DataFrame([
        {
            "algorithm": "Apriori",
            "runtime_ms": round(t_ap, 2),
            "n_frequent_itemsets": len(fi_ap),
            "n_rules": len(r_ap),
            "matches_other": set_ap == set_fp,
        },
        {
            "algorithm": "FP-Growth",
            "runtime_ms": round(t_fp, 2),
            "n_frequent_itemsets": len(fi_fp),
            "n_rules": len(r_fp),
            "matches_other": set_ap == set_fp,
        },
    ])


# =====================================================================
# 2. SPARSE INTERACTION MATRIX & RECOMMENDERS
# =====================================================================

def build_interaction_matrix(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    item_col: str = "course_id_DI",
    value_col: Optional[str] = None,
) -> Tuple[sparse.csr_matrix, Dict[Any, int], Dict[Any, int], List[Any], List[Any]]:
    """Build a CSR sparse user-item matrix and bidirectional ID maps."""
    sub = df[[user_col, item_col] + ([value_col] if value_col else [])].dropna(subset=[user_col, item_col])
    users = sorted(sub[user_col].astype(str).unique().tolist())
    items = sorted(sub[item_col].astype(str).unique().tolist())
    u2i = {u: idx for idx, u in enumerate(users)}
    it2i = {it: idx for idx, it in enumerate(items)}

    rows = sub[user_col].astype(str).map(u2i).to_numpy()
    cols = sub[item_col].astype(str).map(it2i).to_numpy()
    if value_col:
        vals = pd.to_numeric(sub[value_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
    else:
        vals = np.ones(len(sub), dtype=np.float32)

    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    mat.sum_duplicates()
    if value_col is None:
        mat.data = np.ones_like(mat.data, dtype=np.float32)
    return mat, u2i, it2i, users, items


def _apply_iuf_weighting(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """Inverse User Frequency (IUF) weighting: penalizes users interacting with too many items."""
    n_items = mat.shape[1]
    u_deg = np.asarray((mat > 0).sum(axis=1)).ravel().astype(np.float32)
    weights = np.log1p(n_items / np.maximum(u_deg, 1.0))
    return sparse.diags(weights) @ mat


def _row_normalize_l2(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    inv = np.where(norms > 0, 1.0 / norms, 0.0)
    return sparse.diags(inv) @ mat


class BaseRecommender:
    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "BaseRecommender":
        raise NotImplementedError

    def score_items(self, user_id: Any) -> Dict[str, float]:
        raise NotImplementedError

    def recommend(self, user_id: Any, top_k: int = 5, exclude_seen: bool = True) -> List[Tuple[str, float]]:
        scores = self.score_items(user_id)
        if exclude_seen:
            seen = self._seen.get(str(user_id), set())
            scores = {it: sc for it, sc in scores.items() if it not in seen}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


class PopularityRecommender(BaseRecommender):
    """Cold-start popularity baseline ranked by unique user count."""

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "PopularityRecommender":
        sub = df[[user_col, item_col]].dropna()
        self._seen: Dict[str, Set[str]] = sub.groupby(sub[user_col].astype(str))[item_col].apply(lambda s: set(s.astype(str))).to_dict()
        counts = sub.groupby(sub[item_col].astype(str))[user_col].nunique()
        max_c = float(counts.max()) if len(counts) else 1.0
        self.pop_scores_: Dict[str, float] = (counts / max_c).to_dict()
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        return dict(self.pop_scores_)


class ItemBasedCF(BaseRecommender):
    """Item-Based Collaborative Filtering supporting 'cosine', 'iuf_cosine', and 'jaccard'."""

    def __init__(self, similarity: Literal["iuf_cosine", "cosine", "jaccard"] = "iuf_cosine", shrinkage: float = 10.0):
        self.similarity = similarity
        self.shrinkage = shrinkage

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "ItemBasedCF":
        self.mat_, self.u2i_, self.it2i_, self.users_, self.items_ = build_interaction_matrix(df, user_col, item_col, value_col)
        self._seen: Dict[str, Set[str]] = {}
        for u, idx in self.u2i_.items():
            start, end = self.mat_.indptr[idx], self.mat_.indptr[idx + 1]
            self._seen[u] = {self.items_[c] for c in self.mat_.indices[start:end]}

        X = self.mat_.copy()
        if self.similarity == "iuf_cosine":
            X_w = _apply_iuf_weighting(X)
            item_mat = _row_normalize_l2(X_w.T.tocsr())
            sim = (item_mat @ item_mat.T).toarray()
        elif self.similarity == "cosine":
            item_mat = _row_normalize_l2(X.T.tocsr())
            sim = (item_mat @ item_mat.T).toarray()
        elif self.similarity == "jaccard":
            B = X.copy()
            B.data = np.ones_like(B.data, dtype=np.float32)
            inter = (B.T @ B).toarray()
            deg = np.asarray(B.sum(axis=0)).ravel()
            union = deg[:, None] + deg[None, :] - inter
            sim = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        else:
            raise ValueError(f"Unsupported similarity: {self.similarity}")

        # Shrinkage against noisy low-co-occurrence pairs
        if self.shrinkage > 0:
            B = X.copy()
            B.data = np.ones_like(B.data, dtype=np.float32)
            cooc = (B.T @ B).toarray()
            sim = sim * (cooc / (cooc + self.shrinkage))

        np.fill_diagonal(sim, 0.0)
        self.sim_matrix_ = sim.astype(np.float32)
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        uid = str(user_id)
        if uid not in self.u2i_:
            return {}
        u_idx = self.u2i_[uid]
        u_vec = self.mat_.getrow(u_idx).toarray().ravel()
        raw_scores = u_vec @ self.sim_matrix_
        max_s = float(np.max(raw_scores)) if raw_scores.size and np.max(raw_scores) > 0 else 1.0
        return {self.items_[j]: float(raw_scores[j] / max_s) for j in range(len(self.items_)) if raw_scores[j] > 0}


class UserBasedCF(BaseRecommender):
    """User-Based Collaborative Filtering using cosine or IUF-cosine similarity."""

    def __init__(self, similarity: Literal["iuf_cosine", "cosine"] = "cosine", n_neighbors: int = 30):
        self.similarity = similarity
        self.n_neighbors = n_neighbors

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "UserBasedCF":
        self.mat_, self.u2i_, self.it2i_, self.users_, self.items_ = build_interaction_matrix(df, user_col, item_col, value_col)
        self._seen: Dict[str, Set[str]] = {}
        for u, idx in self.u2i_.items():
            start, end = self.mat_.indptr[idx], self.mat_.indptr[idx + 1]
            self._seen[u] = {self.items_[c] for c in self.mat_.indices[start:end]}

        X = self.mat_.copy()
        if self.similarity == "iuf_cosine":
            # Inverse Item Frequency weighting for user similarity
            n_users = X.shape[0]
            i_deg = np.asarray((X > 0).sum(axis=0)).ravel().astype(np.float32)
            w = np.log1p(n_users / np.maximum(i_deg, 1.0))
            X = X @ sparse.diags(w)
        self.user_norm_ = _row_normalize_l2(X.tocsr())
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        uid = str(user_id)
        if uid not in self.u2i_:
            return {}
        u_idx = self.u2i_[uid]
        u_vec = self.user_norm_.getrow(u_idx)
        sims = (u_vec @ self.user_norm_.T).toarray().ravel()
        sims[u_idx] = 0.0
        if self.n_neighbors < len(sims):
            top_idx = np.argpartition(sims, -self.n_neighbors)[-self.n_neighbors:]
        else:
            top_idx = np.arange(len(sims))
        mask = np.zeros_like(sims)
        mask[top_idx] = np.maximum(sims[top_idx], 0.0)
        raw_scores = mask @ self.mat_
        max_s = float(np.max(raw_scores)) if raw_scores.size and np.max(raw_scores) > 0 else 1.0
        return {self.items_[j]: float(raw_scores[j] / max_s) for j in range(len(self.items_)) if raw_scores[j] > 0}


class SVDRecommender(BaseRecommender):
    """Matrix Factorization baseline using TruncatedSVD on the user-item matrix."""

    def __init__(self, n_components: int = 16, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "SVDRecommender":
        self.mat_, self.u2i_, self.it2i_, self.users_, self.items_ = build_interaction_matrix(df, user_col, item_col, value_col)
        self._seen: Dict[str, Set[str]] = {}
        for u, idx in self.u2i_.items():
            start, end = self.mat_.indptr[idx], self.mat_.indptr[idx + 1]
            self._seen[u] = {self.items_[c] for c in self.mat_.indices[start:end]}

        n_comp = min(self.n_components, max(1, min(self.mat_.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.user_factors_ = svd.fit_transform(self.mat_)
        self.item_factors_ = svd.components_
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        uid = str(user_id)
        if uid not in self.u2i_:
            return {}
        raw = self.user_factors_[self.u2i_[uid]] @ self.item_factors_
        min_v, max_v = float(np.min(raw)), float(np.max(raw))
        span = (max_v - min_v) if (max_v - min_v) > 1e-12 else 1.0
        return {self.items_[j]: float((raw[j] - min_v) / span) for j in range(len(self.items_))}


class AssociationRuleRecommender(BaseRecommender):
    """Uses FP-Growth association rules to recommend consequents from a user's history."""

    def __init__(self, min_support: float = 0.05, min_confidence: float = 0.2, min_lift: float = 1.0):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "AssociationRuleRecommender":
        sub = df[[user_col, item_col]].dropna()
        self._seen: Dict[str, Set[str]] = sub.groupby(sub[user_col].astype(str))[item_col].apply(lambda s: set(s.astype(str))).to_dict()
        txs = [sorted(v) for v in self._seen.values() if len(v) >= 1]
        self.itemsets_, self.rules_ = fpgrowth_mine(
            txs, min_support=self.min_support, min_confidence=self.min_confidence, min_lift=self.min_lift
        )
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        seen = self._seen.get(str(user_id), set())
        if not seen or self.rules_.empty:
            return {}
        scores: Dict[str, float] = defaultdict(float)
        for _, row in self.rules_.iterrows():
            if set(row["antecedents"]).issubset(seen):
                strength = float(row["confidence"]) * float(row["lift"])
                for cons in row["consequents"]:
                    if cons not in seen:
                        scores[cons] = max(scores[cons], strength)
        if not scores:
            return {}
        max_s = max(scores.values())
        return {k: v / max_s for k, v in scores.items()}


class HybridRecommender(BaseRecommender):
    """Weighted blend of ItemBasedCF, SVD, Association Rules, and Popularity fallback."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        cf_similarity: Literal["iuf_cosine", "cosine", "jaccard"] = "iuf_cosine",
        min_support: float = 0.05,
    ):
        self.weights = weights or {"item_cf": 0.45, "svd": 0.25, "rules": 0.20, "pop": 0.10}
        self.cf_similarity = cf_similarity
        self.min_support = min_support

    def fit(self, df: pd.DataFrame, user_col: str = "userid_DI", item_col: str = "course_id_DI", value_col: Optional[str] = None) -> "HybridRecommender":
        self.models_: Dict[str, BaseRecommender] = {
            "item_cf": ItemBasedCF(similarity=self.cf_similarity).fit(df, user_col, item_col, value_col),
            "svd": SVDRecommender(n_components=16).fit(df, user_col, item_col, value_col),
            "rules": AssociationRuleRecommender(min_support=self.min_support).fit(df, user_col, item_col, value_col),
            "pop": PopularityRecommender().fit(df, user_col, item_col, value_col),
        }
        self._seen = self.models_["pop"]._seen
        return self

    def score_items(self, user_id: Any) -> Dict[str, float]:
        combined: Dict[str, float] = defaultdict(float)
        for name, model in self.models_.items():
            w = self.weights.get(name, 0.0)
            if w <= 0:
                continue
            sc = model.score_items(user_id)
            for item, val in sc.items():
                combined[item] += w * val
        return dict(combined)


# =====================================================================
# 3. OFFLINE EVALUATION (LEAVE-ONE-OUT & BENCHMARK)
# =====================================================================

def leave_one_out_split(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    item_col: str = "course_id_DI",
    time_col: Optional[str] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """
    Hold out 1 interaction per user having >= 2 unique items.
    If time_col is given, holds out the most recent interaction; else deterministic random pick.
    """
    rng = np.random.default_rng(seed)
    work = df.dropna(subset=[user_col, item_col]).copy()
    work[user_col] = work[user_col].astype(str)
    work[item_col] = work[item_col].astype(str)
    work = work.drop_duplicates(subset=[user_col, item_col])

    if time_col and time_col in work.columns:
        work = work.sort_values(time_col)

    test_indices: List[Any] = []
    test_pairs: List[Tuple[str, str]] = []
    for uid, grp in work.groupby(user_col):
        if len(grp) < 2:
            continue
        pick = grp.index[-1] if (time_col and time_col in work.columns) else rng.choice(grp.index.to_numpy())
        test_indices.append(pick)
        test_pairs.append((uid, str(work.loc[pick, item_col])))

    train_df = work.drop(index=test_indices).reset_index(drop=True)
    return train_df, test_pairs


def evaluate_recommender(
    model: BaseRecommender,
    test_pairs: Sequence[Tuple[str, str]],
    catalog_size: int,
    k: int = 5,
) -> Dict[str, float]:
    """
    Compute top-K ranking metrics on Leave-One-Out test pairs:
    - HitRate@K (Recall@K for LOO)
    - Precision@K
    - Recall@K
    - NDCG@K
    - MRR@K
    - Coverage@K
    """
    hits = 0
    ndcg_sum = 0.0
    mrr_sum = 0.0
    recommended_items: Set[str] = set()
    n = len(test_pairs)
    if n == 0:
        return {"n_eval_users": 0, "HitRate@K": 0.0, "Precision@K": 0.0, "Recall@K": 0.0, "NDCG@K": 0.0, "MRR@K": 0.0, "Coverage@K": 0.0}

    for uid, target_item in test_pairs:
        recs = [it for it, _ in model.recommend(uid, top_k=k, exclude_seen=True)]
        recommended_items.update(recs)
        if target_item in recs:
            rank = recs.index(target_item) + 1  # 1-indexed
            hits += 1
            ndcg_sum += 1.0 / math.log2(rank + 1)
            mrr_sum += 1.0 / rank

    hr = hits / n
    return {
        "n_eval_users": n,
        f"HitRate@{k}": round(hr, 4),
        f"Precision@{k}": round(hr / k, 4),
        f"Recall@{k}": round(hr, 4),
        f"NDCG@{k}": round(ndcg_sum / n, 4),
        f"MRR@{k}": round(mrr_sum / n, 4),
        f"Coverage@{k}": round(len(recommended_items) / max(catalog_size, 1), 4),
    }


def benchmark_models(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    item_col: str = "course_id_DI",
    k: int = 5,
    min_support: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Train & benchmark Popularity, ItemBasedCF (cosine & IUF), UserBasedCF, SVD, Rules, and Hybrid."""
    train_df, test_pairs = leave_one_out_split(df, user_col=user_col, item_col=item_col, seed=seed)
    catalog_size = int(train_df[item_col].nunique())

    models = {
        "Popularity": PopularityRecommender(),
        "ItemCF (Cosine)": ItemBasedCF(similarity="cosine"),
        "ItemCF (IUF-Cosine)": ItemBasedCF(similarity="iuf_cosine"),
        "ItemCF (Jaccard)": ItemBasedCF(similarity="jaccard"),
        "UserCF (Cosine)": UserBasedCF(similarity="cosine"),
        "SVD (Latent Factors)": SVDRecommender(n_components=16, random_state=seed),
        "FP-Growth Rules": AssociationRuleRecommender(min_support=min_support),
        "Hybrid (Weighted)": HybridRecommender(min_support=min_support),
    }

    rows = []
    for name, mdl in models.items():
        t0 = time.perf_counter()
        mdl.fit(train_df, user_col=user_col, item_col=item_col)
        metrics = evaluate_recommender(mdl, test_pairs, catalog_size=catalog_size, k=k)
        metrics["fit_eval_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        rows.append({"model": name, **metrics})

    res = pd.DataFrame(rows).sort_values(f"NDCG@{k}", ascending=False).reset_index(drop=True)
    return res


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Apriori, FP-Growth & Collaborative Filtering benchmark.")
    parser.add_argument("--data", type=str, required=False, help="Path to CSV (e.g., CNPC_cleaned.csv)")
    parser.add_argument("--user_col", type=str, default="userid_DI")
    parser.add_argument("--item_col", type=str, default="course_id_DI")
    parser.add_argument("--min_support", type=float, default=0.05)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.data:
        df_in = pd.read_csv(args.data)
        txs = build_user_transactions(df_in, args.user_col, args.item_col, min_items=2)
        print("=== Apriori vs FP-Growth ===")
        print(compare_apriori_vs_fpgrowth(txs, min_support=args.min_support))
        print("\n=== Recommender Benchmark (Leave-One-Out) ===")
        print(benchmark_models(df_in, args.user_col, args.item_col, k=args.k, min_support=args.min_support))
    else:
        print("Usage: python 03_recsys_engine.py --data CNPC_cleaned.csv --min_support 0.05 --k 5")
