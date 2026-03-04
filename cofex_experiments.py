# -*- coding: utf-8 -*-
"""
cofex_experiments.py

A unified pipeline to reproduce CoFEx (coarse->fine->CF) and baselines
(LIME, SHAP, ELI5 Permutation Importance, PDP), plus counterfactuals
(Wachter-style & Growing Spheres), stability/consistency (RQ2/RQ5), and
faithfulness metrics (deletion curve / sufficiency / comprehensiveness).

Usage (examples):
  python cofex_experiments.py --dataset_dir "/Users/ding/PycharmProjects/CoFEx/Datasets/AEEEM" \
    --models RF LR MLP --seeds 3 --cv 3 --run RQ1 RQ2 RQ3 RQ5 --explainers COFEX LIME SHAP ELI5 PDP

  # 仅跑 CoFEx + 稳定性30次扰动（RQ2）
  python cofex_experiments.py --dataset_dir "/Users/ding/PycharmProjects/CoFEx/Datasets/AEEEM" \
    --models RF --seeds 3 --cv 3 --run RQ2 --explainers COFEX --repeats 30 --noise 0.01

Outputs will be saved under ./artifacts/
"""

import os, sys, json, argparse, glob, re, warnings, math, random, itertools
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.metrics import pairwise_distances
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from scipy.io import arff
# Optional imports (LIME/SHAP). If missing, we fallback gracefully.
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    _HAS_LIME = True
except Exception:
    _HAS_LIME = False

warnings.filterwarnings("ignore", category=UserWarning)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------
# Utils
# ---------------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def is_label_column(name: str) -> bool:
    name_low = name.lower()
    return name_low in ["bug", "bugs", "is_buggy", "isbuggy", "defects", "defect", "label", "target", "class"]

def load_tables(dataset_dir: str) -> Dict[str, pd.DataFrame]:
    """
    加载目录下所有 .csv 与 .arff，返回 {name: DataFrame}
    - 对 ARFF：使用 scipy.io.arff.loadarff -> numpy structured -> pandas DataFrame
    - 自动处理 bytes -> str
    """
    paths = sorted(glob.glob(os.path.join(dataset_dir, "*.csv")) +
                   glob.glob(os.path.join(dataset_dir, "*.arff")))
    if not paths:
        raise FileNotFoundError(f"No CSV/ARFF files found in: {dataset_dir}")

    data = {}
    for fp in paths:
        name = os.path.splitext(os.path.basename(fp))[0]
        ext = os.path.splitext(fp)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(fp)
        else:  # .arff
            arr, meta = arff.loadarff(fp)
            df = pd.DataFrame(arr)

            # ARFF 里 nominal/string 常是 bytes，需要转成 str
            for c in df.columns:
                if pd.api.types.is_object_dtype(df[c]):
                    try:
                        df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)
                    except Exception:
                        pass
        data[name] = df
    return data

# --- 替换原来的标签/特征拆分函数 ---
def split_Xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    自动检测标签列；支持：
    - 数值标签（0/1 或 计数）
    - 字符/bytes 标签（如 'true'/'false', 'yes'/'no' 等）
    非数值特征会 one-hot（避免丢信息），再转 numpy
    """
    # 1) 找标签列
    label_cols = [c for c in df.columns if is_label_column(c)]
    if not label_cols:
        # 兼容常见名称（AEEEM/NASA 变体）
        candidates = [c for c in df.columns if c.lower() in ["buggy", "bug", "defects", "defect", "is_defective"]]
        label_cols = candidates if candidates else [df.columns[-1]]
    y_raw = df[label_cols[0]]

    # 2) 统一标签到 0/1
    if pd.api.types.is_numeric_dtype(y_raw):
        y = (y_raw.values > 0).astype(int) if len(np.unique(y_raw)) > 2 else y_raw.astype(int).values
    else:
        # 先把 bytes -> str
        y_str = y_raw.astype(str).str.lower().values
        pos_set = {"1","true","yes","bug","defect","buggy","defective"}
        y = np.array([1 if v in pos_set else 0 for v in y_str], dtype=int)

    # 3) 构建特征矩阵：数值 + one-hot
    Xdf = df.drop(columns=[label_cols[0]])
    # 先把 bytes -> str
    for c in Xdf.columns:
        if pd.api.types.is_object_dtype(Xdf[c]):
            try:
                Xdf[c] = Xdf[c].apply(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)
            except Exception:
                pass

    num_df = Xdf.select_dtypes(include=[np.number])
    cat_df = Xdf.select_dtypes(exclude=[np.number])

    if cat_df.shape[1] > 0:
        # One-hot；避免级联爆炸：只对低基数列做（比如 <= 20）
        low_card = [c for c in cat_df.columns if cat_df[c].nunique(dropna=True) <= 20]
        high_card = [c for c in cat_df.columns if c not in low_card]
        if high_card:
            # 高基数（如文件名等）直接丢弃，避免噪声与维度爆炸
            cat_df = cat_df[low_card]

        if cat_df.shape[1] > 0:
            cat_oh = pd.get_dummies(cat_df, dummy_na=False, drop_first=True)
            Xdf_final = pd.concat([num_df, cat_oh], axis=1)
        else:
            Xdf_final = num_df
    else:
        Xdf_final = num_df

    Xdf_final = Xdf_final.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feat_names = list(Xdf_final.columns)
    X = Xdf_final.values.astype(float)
    return X, y, feat_names

def build_feature_blocks(feat_names: List[str], K_clusters: int = 4) -> Dict[str, List[int]]:
    """
    Heuristic expert-defined blocks by name patterns,
    plus correlation cluster validation will be done in CoFEx.
    """
    groups = {
        "complexity": [],
        "churn": [],
        "process": [],
        "entropy": [],
        "history": [],
        "other": []
    }
    for i, name in enumerate(feat_names):
        n = name.lower()
        if re.search(r"cyclo|comp(lex|)|loc|wmc|rfc|dit|lcom|cbo|noc|cc", n):
            groups["complexity"].append(i)
        elif re.search(r"churn|added|deleted|modified|revisions|commits|la|ld|lt|nd|ns|nf|entropy.*change", n):
            groups["churn"].append(i)
        elif re.search(r"process|owner|bugfix|dev|author|exp|sctr|ndev|age|nrev|nref", n):
            groups["process"].append(i)
        elif re.search(r"entropy|ent", n) and i not in groups["churn"]:
            groups["entropy"].append(i)
        elif re.search(r"hist|past|bug|defect|fix", n):
            groups["history"].append(i)
        else:
            groups["other"].append(i)
    # remove empties
    blocks = {k: v for k, v in groups.items() if len(v) > 0}
    # limit number of blocks roughly; merge tiny "other" if too small
    if "other" in blocks and len(blocks["other"]) <= 1 and len(blocks) > 1:
        # merge into complexity
        tgt = "complexity" if "complexity" in blocks else list(blocks.keys())[0]
        blocks[tgt] = sorted(set(blocks[tgt] + blocks["other"]))
        del blocks["other"]
    return blocks

# ---------------------------
# CoFEx core
# ---------------------------
def _batch_predict_proba(model, X, proba_index: int):
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        if p.ndim == 1:
            p = np.c_[1 - p, p]
        return p[:, proba_index]
    elif hasattr(model, "decision_function"):
        z = model.decision_function(X).ravel()
        p = 1.0 / (1.0 + np.exp(-z))
        return p if proba_index == 1 else 1 - p
    else:
        y = model.predict(X)
        return (y == 1).astype(float) if proba_index == 1 else (y == 0).astype(float)

def cofex_explanation_pipeline(
    model,
    x: np.ndarray,
    X_train: np.ndarray,
    feature_blocks: Dict[str, List[int]],
    strategy: str = 'median',
    K_blocks: int = 2,
    K_clusters: Optional[int] = None,
    proba_index: int = 1,
    flip_threshold: float = 0.5,
    cf_steps: int = 10,
    top_features_per_block: int = 1,
    immutable_features: Optional[Iterable[int]] = None,
    bounds: Optional[Dict[int, Tuple[float, float]]] = None,
    monotonic: Optional[Dict[int, int]] = None,
    alpha_schedule: Optional[np.ndarray] = None
):
    """
    Returns dict: y_orig, coarse, fine, auto_clusters, counterfactual, flip_target
    """
    immutable = set(immutable_features or [])
    bounds = bounds or {}
    monotonic = monotonic or {}
    if alpha_schedule is None:
        alpha_schedule = np.linspace(0.1, 1.0, cf_steps)

    explanation_result = {}
    # 0) ref stats
    ref_stats = np.median(X_train, axis=0) if strategy == 'median' else np.mean(X_train, axis=0)

    # 1) original
    x = np.asarray(x).ravel()
    y_orig = float(_batch_predict_proba(model, x.reshape(1, -1), proba_index)[0])
    explanation_result['y_orig'] = y_orig

    flip_to_positive = (y_orig < flip_threshold)
    explanation_result['flip_target'] = int(flip_to_positive)

    # 2) coarse
    coarse_scores = {}
    masked_X, block_names = [], []
    for bn, idxs in feature_blocks.items():
        xs = x.copy()
        idxs = np.asarray(idxs, dtype=int)
        xs[idxs] = ref_stats[idxs]
        masked_X.append(xs)
        block_names.append(bn)
    if masked_X:
        y_masked = _batch_predict_proba(model, np.vstack(masked_X), proba_index)
        for bn, ym in zip(block_names, y_masked):
            coarse_scores[bn] = y_orig - float(ym)
    explanation_result['coarse'] = coarse_scores

    # 3) fine
    sorted_blocks = sorted(coarse_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_blocks = [b for b, _ in sorted_blocks[:max(1, K_blocks)]]
    fine_scores = {}
    for bn in top_blocks:
        idxs = np.asarray(feature_blocks[bn], dtype=int)
        X_fine = np.tile(x, (len(idxs), 1))
        X_fine[np.arange(len(idxs)), idxs] = ref_stats[idxs]
        y_fine = _batch_predict_proba(model, X_fine, proba_index)
        fine_scores[bn] = {int(idx): float(y_orig - yf) for idx, yf in zip(idxs, y_fine)}
    explanation_result['fine'] = fine_scores

    # 4) Auto clustering (Spearman)
    rho, _ = spearmanr(X_train, axis=0)
    if isinstance(rho, float):
        rho = np.array([[1.0]])
    rho = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(rho, -1.0, 1.0, out=rho)
    dist_sq = 1.0 - np.abs(rho)
    np.fill_diagonal(dist_sq, 0.0)
    Z = linkage(squareform(dist_sq, checks=False), method='average')
    if K_clusters is None:
        # heuristic based on elbow-ish: sqrt(#features)
        K_clusters = max(2, int(round(math.sqrt(X_train.shape[1]))))
    cluster_ids = fcluster(Z, t=int(K_clusters), criterion='maxclust')
    auto_blocks: Dict[int, List[int]] = {}
    for fi, cid in enumerate(cluster_ids):
        auto_blocks.setdefault(int(cid), []).append(int(fi))
    explanation_result['auto_clusters'] = auto_blocks

    # 5) Counterfactual: greedy single-feature with constraints
    # build candidates
    candidates: List[int] = []
    for bn in top_blocks:
        ranked = sorted(fine_scores[bn].items(), key=lambda kv: abs(kv[1]), reverse=True)
        for idx, _ in ranked[:max(1, top_features_per_block)]:
            if idx not in immutable:
                candidates.append(int(idx))

    x_cf = x.copy()
    applied_change = None
    tried: List[int] = []

    def _clip(v: float, lo_hi: Tuple[float, float]) -> float:
        lo, hi = lo_hi
        return float(np.clip(v, lo, hi))

    for idx in candidates:
        tried.append(idx)
        original = float(x[idx])
        ref = float(ref_stats[idx])

        # Monotonic steering
        if idx in monotonic:
            sign = monotonic[idx]  # +1 or -1
            if flip_to_positive:
                target = max(ref, original) if sign > 0 else min(ref, original)
            else:
                target = min(ref, original) if sign > 0 else max(ref, original)
        else:
            target = ref

        if idx in bounds:
            target = _clip(target, bounds[idx])

        for alpha in alpha_schedule:
            x_cf[idx] = (1 - alpha) * original + alpha * target
            if idx in bounds:
                x_cf[idx] = _clip(x_cf[idx], bounds[idx])

            y_cf = float(_batch_predict_proba(model, x_cf[None, :], proba_index)[0])

            if flip_to_positive and (y_cf >= flip_threshold):
                applied_change = {'feature': int(idx), 'alpha': float(alpha),
                                  'original': original, 'target': float(target)}
                explanation_result['counterfactual'] = {
                    'x_cf': x_cf.copy(), 'applied_change': applied_change,
                    'candidates_tried': tried, 'y_cf': y_cf,
                }
                return explanation_result
            if (not flip_to_positive) and (y_cf < flip_threshold):
                applied_change = {'feature': int(idx), 'alpha': float(alpha),
                                  'original': original, 'target': float(target)}
                explanation_result['counterfactual'] = {
                    'x_cf': x_cf.copy(), 'applied_change': applied_change,
                    'candidates_tried': tried, 'y_cf': y_cf,
                }
                return explanation_result
        x_cf[idx] = original

    explanation_result['counterfactual'] = None
    return explanation_result

# ---------------------------
# Faithfulness metrics
# ---------------------------
def topk_from_union_scores(fine_scores: Dict[str, Dict[int, float]], k: int) -> List[int]:
    union = {}
    for _, fs in fine_scores.items():
        for fid, s in fs.items():
            union[fid] = max(union.get(fid, 0.0), abs(s))
    ranked = sorted(union.items(), key=lambda kv: kv[1], reverse=True)
    return [fid for fid, _ in ranked[:k]]

def deletion_curve(model, x, proba_index, ranked_feats: List[int], steps: int = 10, ref_vals: Optional[np.ndarray]=None):
    xs = x.copy()
    if ref_vals is None:
        ref_vals = np.zeros_like(x)
    probs = [float(_batch_predict_proba(model, xs[None,:], proba_index)[0])]
    chunk = max(1, len(ranked_feats)//steps)
    for t in range(0, len(ranked_feats), chunk):
        idxs = ranked_feats[t:t+chunk]
        xs[idxs] = ref_vals[idxs]
        probs.append(float(_batch_predict_proba(model, xs[None,:], proba_index)[0]))
    return np.array(probs)

def sufficiency_comprehensiveness(model, x, proba_index, important_feats: List[int], ref_vals: np.ndarray):
    y0 = float(_batch_predict_proba(model, x[None,:], proba_index)[0])
    idx_imp = np.array(important_feats, dtype=int)
    idx_other = np.setdiff1d(np.arange(x.size), idx_imp)

    x_suf = x.copy()
    x_suf[idx_other] = ref_vals[idx_other]
    y_suf = float(_batch_predict_proba(model, x_suf[None,:], proba_index)[0])

    x_comp = x.copy()
    x_comp[idx_imp] = ref_vals[idx_imp]
    y_comp = float(_batch_predict_proba(model, x_comp[None,:], proba_index)[0])

    suff = y_suf / (y0 + 1e-12)
    comp = 1.0 - (y_comp / (y0 + 1e-12))
    return float(suff), float(comp)

def jaccard(a: List[int], b: List[int]) -> float:
    A, B = set(a), set(b)
    if not A and not B: return 1.0
    return len(A & B) / max(1, len(A | B))

# ---------------------------
# Baselines (lightweight wrappers)
# ---------------------------
def explain_lime(model, X_train, x, feature_names):
    if not _HAS_LIME:
        return {}
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        discretize_continuous=True,
        mode='classification'
    )
    exp = explainer.explain_instance(x, model.predict_proba, num_features=min(10, len(feature_names)))
    # return dict {feat_idx: weight}
    weights = {}
    for name, w in exp.as_list(label=1):
        # name may be 'feat <= x' ; parse index by name match
        # fallback: ignore parsing complexities; only return names
        weights[name] = float(w)
    return weights

def explain_shap(model, X_train, X_batch, model_type="auto"):
    if not _HAS_SHAP:
        return None
    try:
        if model_type == "tree" or hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X_train, min(200, len(X_train))))
        vals = explainer.shap_values(X_batch)
        # binary: vals is list [class0, class1]; take class1
        if isinstance(vals, list) and len(vals) == 2:
            return vals[1]
        return vals
    except Exception:
        return None

def explain_eli5_perm_importance(model, X_val, y_val, n_repeats=10, random_state=0):
    pi = permutation_importance(model, X_val, y_val, scoring="roc_auc", n_repeats=n_repeats, random_state=random_state)
    # return array of importances
    return pi.importances_mean

def compute_pdp(model, X_val, feat_index):
    # return grid values and averaged predictions
    values = np.linspace(np.nanpercentile(X_val[:, feat_index], 5),
                         np.nanpercentile(X_val[:, feat_index], 95), 20)
    X_tmp = np.tile(np.median(X_val, axis=0), (len(values), 1))
    X_tmp[:, feat_index] = values
    proba = _batch_predict_proba(model, X_tmp, proba_index=1)
    return values, proba

# ---------------------------
# Counterfactuals (Wachter & Growing Spheres)
# ---------------------------
def wachter_counterfactual(model, x, proba_index=1, target=1, lam=0.01, lr=0.1, steps=500,
                           bounds: Optional[Dict[int, Tuple[float,float]]] = None, immutable: Optional[Iterable[int]]=None):
    """
    Simple gradient-free approximation using finite differences on decision_function / predict_proba.
    If decision_function not available, use predict_proba and approximate gradient numerically.
    """
    immutable = set(immutable or [])
    xcf = x.copy().astype(float)
    for t in range(steps):
        # numerical gradient (finite diff)
        grad = np.zeros_like(xcf)
        base = float(_batch_predict_proba(model, xcf[None,:], proba_index)[0])
        eps = 1e-3
        for j in range(len(xcf)):
            if j in immutable: continue
            x2 = xcf.copy()
            x2[j] += eps
            f2 = float(_batch_predict_proba(model, x2[None,:], proba_index)[0])
            grad[j] = (f2 - base) / eps

        # objective: move probability toward target
        direction = 1.0 if target == 1 else -1.0
        step = direction * grad - lam * (xcf - x)  # proximity regularization
        xcf = xcf + lr * step

        if bounds:
            for j, (lo, hi) in bounds.items():
                xcf[j] = float(np.clip(xcf[j], lo, hi))

        p = float(_batch_predict_proba(model, xcf[None,:], proba_index)[0])
        if (target == 1 and p >= 0.5) or (target == 0 and p < 0.5):
            return xcf, p, t+1
    return None, float(_batch_predict_proba(model, xcf[None,:], proba_index)[0]), steps

def growing_spheres_cf(model, x, proba_index=1, target=1, init_radius=0.01, step=0.01, max_radius=5.0, samples=500,
                       bounds: Optional[Dict[int, Tuple[float,float]]] = None, immutable: Optional[Iterable[int]]=None):
    rng = np.random.default_rng(0)
    radius = init_radius
    immutable = set(immutable or [])
    mutable_idx = np.array([i for i in range(len(x)) if i not in immutable], dtype=int)
    if len(mutable_idx) == 0: return None, float(_batch_predict_proba(model, x[None,:], proba_index)[0]), 0
    while radius <= max_radius:
        Z = rng.normal(0, 1, size=(samples, len(mutable_idx)))
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        Z = Z * radius
        Xcand = np.tile(x, (samples,1))
        Xcand[:, mutable_idx] += Z
        if bounds:
            for j, (lo, hi) in bounds.items():
                Xcand[:, j] = np.clip(Xcand[:, j], lo, hi)
        p = _batch_predict_proba(model, Xcand, proba_index)
        if target == 1:
            ok = np.where(p >= 0.5)[0]
        else:
            ok = np.where(p < 0.5)[0]
        if len(ok) > 0:
            # choose nearest candidate
            d = np.linalg.norm(Xcand[ok] - x, ord=1, axis=1)
            k = ok[np.argmin(d)]
            return Xcand[k], float(p[k]), radius
        radius += step
    return None, float(_batch_predict_proba(model, x[None,:], proba_index)[0]), radius

# ---------------------------
# Training & Evaluation
# ---------------------------
def get_model(name: str, seed: int):
    name = name.upper()
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced")
    if name == "LR":
        return LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced")
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64,32), activation="relu", alpha=1e-4,
                             random_state=seed, max_iter=400)
    raise ValueError(f"Unknown model: {name}")

def run_fold_training(X, y, model_name: str, seed: int, n_splits=3):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = get_model(model_name, seed)
        clf.fit(Xtr, y[tr])
        proba = _batch_predict_proba(clf, Xte, 1)
        yhat = (proba >= 0.5).astype(int)
        acc = accuracy_score(y[te], yhat)
        p, r, f1, _ = precision_recall_fscore_support(y[te], yhat, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y[te], proba)
        except Exception:
            auc = float("nan")
        metrics = {"acc": acc, "prec": p, "rec": r, "f1": f1, "auc": float(auc)}
        yield fold, clf, scaler, (Xtr, y[tr], Xte, y[te]), metrics

# ---------------------------
# Main experiment runner
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, required=True, help="Directory of AEEEM CSVs")
    ap.add_argument("--models", type=str, nargs="+", default=["RF", "LR", "MLP"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--run", type=str, nargs="+", default=["RQ1","RQ2","RQ3","RQ5"])
    ap.add_argument("--explainers", type=str, nargs="+", default=["COFEX","LIME","SHAP","ELI5","PDP"])
    ap.add_argument("--repeats", type=int, default=1, help="repeats for stability (RQ2)")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian noise sigma for RQ2")
    ap.add_argument("--k_features", type=int, default=10)
    ap.add_argument("--outdir", type=str, default="./artifacts")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    summary = []

    datasets = load_tables(args.dataset_dir)

    for ds_name, df in datasets.items():
        print(f"\n=== Dataset: {ds_name} ===")
        X, y, feat_names = split_Xy(df)
        feature_blocks = build_feature_blocks(feat_names)

        for seed in range(args.seeds):
            seed_everything(seed)
            for model_name in args.models:
                for fold, clf, scaler, (Xtr, ytr, Xte, yte), fold_metrics in run_fold_training(X, y, model_name, seed, args.cv):
                    run_id = f"{ds_name}/model={model_name}/seed={seed}/fold={fold}"
                    outdir = os.path.join(args.outdir, run_id)
                    ensure_dir(outdir)
                    save_json({"feat_names": feat_names, "blocks": feature_blocks, "metrics": fold_metrics}, os.path.join(outdir,"meta.json"))

                    # ---------- RQ1 / RQ2 / RQ5: explanations ----------
                    if any(r in args.run for r in ["RQ1","RQ2","RQ5"]):
                        # stability repeats
                        jacc_scores = []
                        for rep in range(max(1, args.repeats)):
                            # optional perturb
                            Xte_rep = Xte + (np.random.normal(0, args.noise, Xte.shape) if args.noise>0 else 0)
                            # collect top-k per sample (COFEX)
                            topk_lists = []
                            for i in range(Xte_rep.shape[0]):
                                out = cofex_explanation_pipeline(
                                    clf, Xte_rep[i], Xtr, feature_blocks,
                                    K_blocks=3, top_features_per_block=2
                                )
                                fine = out["fine"]
                                topk = topk_from_union_scores(fine, args.k_features)
                                topk_lists.append(topk)
                                if rep == 0 and i < 5:
                                    # 保存少量样本的忠实度指标
                                    ref_vals = np.median(Xtr, axis=0)
                                    curve = deletion_curve(clf, Xte[i], 1, topk, steps=10, ref_vals=ref_vals)
                                    suf, comp = sufficiency_comprehensiveness(clf, Xte[i], 1, topk, ref_vals)
                                    np.save(os.path.join(outdir, f"delcurve_sample{i}.npy"), curve)
                                    save_json({"sufficiency":suf, "comprehensiveness":comp},
                                              os.path.join(outdir, f"faithfulness_sample{i}.json"))
                            # jaccard stability wrt rep0
                            if rep == 0:
                                topk_base = topk_lists
                            else:
                                per_sample = [jaccard(topk_base[i], topk_lists[i]) for i in range(len(topk_lists))]
                                jacc_scores.append(np.mean(per_sample))

                        if args.repeats > 1:
                            save_json({"jaccard_mean": float(np.mean(jacc_scores)),
                                       "jaccard_std": float(np.std(jacc_scores))},
                                      os.path.join(outdir, "rq2_stability.json"))

                        # Baselines (optional): store a simple global importance snapshot
                        base_glob = {}
                        if "ELI5" in args.explainers:
                            imp = explain_eli5_perm_importance(clf, Xte, yte, n_repeats=10, random_state=seed)
                            base_glob["ELI5_perm"] = imp.tolist()
                        if "SHAP" in args.explainers and _HAS_SHAP:
                            sv = explain_shap(clf, Xtr, Xte[:50], model_type="tree" if hasattr(clf,"feature_importances_") else "auto")
                            if sv is not None:
                                base_glob["SHAP_sample_mean_abs"] = np.mean(np.abs(sv), axis=0).tolist()
                        if "PDP" in args.explainers:
                            # store for first few features
                            pdp_dump = {}
                            for fi in range(min(5, Xtr.shape[1])):
                                xs, ys = compute_pdp(clf, Xtr, fi)
                                pdp_dump[str(fi)] = {"grid": xs.tolist(), "proba": ys.tolist()}
                            base_glob["PDP"] = pdp_dump
                        save_json(base_glob, os.path.join(outdir, "baselines_global.json"))

                    # ---------- RQ3: counterfactuals ----------
                    if "RQ3" in args.run:
                        # choose misclassified samples
                        p = _batch_predict_proba(clf, Xte, 1)
                        yhat = (p >= 0.5).astype(int)
                        mis_idx = np.where(yhat != yte)[0].tolist()
                        cf_rows = []
                        bounds = {j:(float(np.min(Xtr[:,j])), float(np.max(Xtr[:,j]))) for j in range(Xtr.shape[1])}
                        for i in mis_idx[:100]:  # limit for speed
                            x0 = Xte[i]
                            target = int(yte[i])  # try to flip to ground-truth
                            # Wachter
                            x_cf, p_cf, iters = wachter_counterfactual(clf, x0, proba_index=1, target=target,
                                                                       lam=0.01, lr=0.1, steps=200, bounds=bounds)
                            if x_cf is not None:
                                l1 = float(np.linalg.norm(x_cf - x0, ord=1))
                                l2 = float(np.linalg.norm(x_cf - x0))
                                changed = int(np.sum(np.abs(x_cf - x0) > 1e-6))
                                cf_rows.append({"i":i, "method":"wachter","success":1,"l1":l1,"l2":l2,"changed":changed,"p_cf":p_cf})
                            else:
                                cf_rows.append({"i":i, "method":"wachter","success":0,"l1":None,"l2":None,"changed":None,"p_cf":p_cf})
                            # Growing Spheres
                            x_cf2, p_cf2, rad = growing_spheres_cf(clf, x0, proba_index=1, target=target,
                                                                   init_radius=0.01, step=0.01, max_radius=2.0,
                                                                   samples=400, bounds=bounds)
                            if x_cf2 is not None:
                                l1 = float(np.linalg.norm(x_cf2 - x0, ord=1))
                                l2 = float(np.linalg.norm(x_cf2 - x0))
                                changed = int(np.sum(np.abs(x_cf2 - x0) > 1e-6))
                                cf_rows.append({"i":i, "method":"growing_spheres","success":1,"l1":l1,"l2":l2,"changed":changed,"p_cf":p_cf2})
                            else:
                                cf_rows.append({"i":i, "method":"growing_spheres","success":0,"l1":None,"l2":None,"changed":None,"p_cf":p_cf2})
                        pd.DataFrame(cf_rows).to_csv(os.path.join(outdir,"rq3_counterfactuals.csv"), index=False)

                    # summary row
                    summary.append({"run": run_id, **fold_metrics})

    # save overall summary
    pd.DataFrame(summary).to_csv(os.path.join(args.outdir, "summary_metrics.csv"), index=False)
    print("\nAll done. See outputs under", args.outdir)

if __name__ == "__main__":
    main()