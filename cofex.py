"""
CoFEx: Coarse-to-Fine Explanation Framework for Black-box Defect Predictors

A model-agnostic explanation framework specifically designed for 
Software Defect Prediction (SDP).
"""

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from typing import Dict, List, Tuple, Optional


def cofex_explanation_pipeline(
    model,
    x: np.ndarray,
    X_train: np.ndarray,
    feature_blocks: Dict[str, List[int]],
    strategy: str = 'median',
    K_blocks: int = 2,
    K_clusters: int = None,
    proba_index: int = 1,
    flip_threshold: float = 0.5,
    cf_steps: int = 10,
    top_features_per_block: int = 1
) -> Dict:
    """
    CoFEx: Coarse-to-Fine Explanation Framework

    Parameters:
    -----------
    model : object
        Trained black-box model with predict_proba(X) -> (n_samples, n_classes).
    x : np.ndarray
        Input sample (1D array).
    X_train : np.ndarray
        Training data (2D array) for statistics and clustering.
    feature_blocks : dict[str, list[int]]
        Expert groupings: {block_name: [feature_indices]}.
    strategy : str
        'median' or 'mean' for reference statistics.
    K_blocks : int
        Number of top blocks for fine-grained step.
    K_clusters : int
        Number of clusters for auto grouping (defaults to K_blocks).
    proba_index : int
        Index of positive class in predict_proba output.
    flip_threshold : float
        Decision threshold for counterfactual search.
    cf_steps : int
        Interpolation granularity between x[idx] and ref_stats[idx].
    top_features_per_block : int
        Features per block to try in CF search.

    Returns:
    --------
    dict with keys: y_orig, coarse, fine, auto_clusters, counterfactual
    """
    explanation_result = {}

    # -------- 0) Reference statistics --------
    if strategy not in ('median', 'mean'):
        raise ValueError("strategy must be 'median' or 'mean'")
    ref_stats = np.median(X_train, axis=0) if strategy == 'median' else np.mean(X_train, axis=0)

    # -------- 1) Original prediction --------
    x = np.asarray(x).ravel()
    y_orig = float(model.predict_proba(x.reshape(1, -1))[0, proba_index])
    explanation_result['y_orig'] = y_orig

    # -------- 2) Coarse (block-wise masking) --------
    coarse_scores = {}
    for block_name, block_indices in feature_blocks.items():
        x_masked = x.copy()
        x_masked[np.array(block_indices, dtype=int)] = ref_stats[np.array(block_indices, dtype=int)]
        y_masked = float(model.predict_proba(x_masked.reshape(1, -1))[0, proba_index])
        coarse_scores[block_name] = y_orig - y_masked
    explanation_result['coarse'] = coarse_scores

    # -------- 3) Fine (feature-wise within top-K blocks) --------
    sorted_blocks = sorted(coarse_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_blocks = [b for b, _ in sorted_blocks[:max(1, K_blocks)]]

    fine_scores = {}
    for block_name in top_blocks:
        fine_scores[block_name] = {}
        for idx in feature_blocks[block_name]:
            x_fine = x.copy()
            x_fine[idx] = ref_stats[idx]
            y_fine = float(model.predict_proba(x_fine.reshape(1, -1))[0, proba_index])
            fine_scores[block_name][int(idx)] = y_orig - y_fine
    explanation_result['fine'] = fine_scores

    # -------- 4) Automatic clustering (correlation-based) --------
    corr = np.corrcoef(X_train.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(corr, -1.0, 1.0, out=corr)

    # Distance matrix: 1 - |corr|
    dist_square = 1.0 - np.abs(corr)
    np.fill_diagonal(dist_square, 0.0)

    dist_condensed = squareform(dist_square, checks=False)
    Z = linkage(dist_condensed, method='average')

    if K_clusters is None:
        K_clusters = max(1, K_blocks)
    cluster_ids = fcluster(Z, t=int(K_clusters), criterion='maxclust')

    clustered_blocks: Dict[int, List[int]] = {}
    for feat_idx, cid in enumerate(cluster_ids):
        clustered_blocks.setdefault(int(cid), []).append(int(feat_idx))
    explanation_result['auto_clusters'] = clustered_blocks

    # -------- 5) Counterfactual (greedy single-feature adjustment) --------
    candidates: List[int] = []
    for block in top_blocks:
        sorted_fine = sorted(fine_scores[block].items(), key=lambda kv: abs(kv[1]), reverse=True)
        for idx, _ in sorted_fine[:max(1, top_features_per_block)]:
            candidates.append(int(idx))

    x_cf = x.copy()
    applied_change = None
    tried = []
    alphas = np.linspace(0.1, 1.0, cf_steps)

    for idx in candidates:
        tried.append(idx)
        original = x[idx]
        ref = ref_stats[idx]
        for alpha in alphas:
            x_cf[idx] = (1 - alpha) * original + alpha * ref
            y_cf = float(model.predict_proba(x_cf.reshape(1, -1))[0, proba_index])
            if y_cf < flip_threshold:
                applied_change = {
                    'feature': int(idx),
                    'alpha': float(alpha),
                    'original': float(original),
                    'ref': float(ref)
                }
                explanation_result['counterfactual'] = {
                    'x_cf': x_cf.copy(),
                    'applied_change': applied_change,
                    'candidates_tried': tried,
                    'y_cf': y_cf,
                }
                return explanation_result
        x_cf[idx] = original

    explanation_result['counterfactual'] = None
    return explanation_result


# -------- Helper Functions --------

def build_feature_blocks(feat_names: List[str], K_clusters: int = 4) -> Dict[str, List[int]]:
    """
    Build feature blocks from feature names using semantic grouping.
    
    Parameters
    ----------
    feat_names : List[str]
        List of feature names
    K_clusters : int
        Number of clusters for auto grouping
        
    Returns
    -------
    Dict[str, List[int]]
        Dictionary mapping block names to feature indices
    """
    # Default semantic groupings for common SDP metrics
    complexity_keywords = ['rfc', 'wmc', 'loc', 'cbo', 'dit', 'noc', 'lcom']
    churn_keywords = ['la', 'ld', 'lt', 'revisions', 'commits', 'nd', 'ns', 'nf']
    process_keywords = ['bugfix', 'past_defects', 'age', 'ndev', 'exp', 'nrev', 'nref']
    entropy_keywords = ['entropy', 'Entropy']
    
    blocks = {}
    assigned = set()
    
    # Group by keywords
    for keyword, block_name in [
        (complexity_keywords, 'Complexity'),
        (churn_keywords, 'Churn'),
        (process_keywords, 'Process'),
        (entropy_keywords, 'Entropy')
    ]:
        indices = []
        for i, name in enumerate(feat_names):
            name_lower = name.lower()
            if any(kw.lower() in name_lower for kw in keyword):
                indices.append(i)
                assigned.add(i)
        if indices:
            blocks[block_name] = indices
    
    # Remaining features go to 'Other'
    remaining = [i for i in range(len(feat_names)) if i not in assigned]
    if remaining:
        blocks['Other'] = remaining
    
    return blocks
