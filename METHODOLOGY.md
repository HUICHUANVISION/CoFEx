# CoFEx Methodology

Detailed description of the CoFEx (Coarse-to-Fine Explanation) framework.

## 1. Problem Statement

When a software module is predicted as defect-prone, developers need:

1. **Why** was it predicted as defective?
2. **Which aspects** of code metrics drove this prediction?
3. **How** can the module be changed to reduce defect likelihood?

## 2. Framework Overview

CoFEx is a four-stage pipeline:

```
Instance → Block Partitioning → Coarse → Fine → Counterfactual
```

## 3. Stage 1: Feature Block Partitioning

### Expert-Defined Blocks

Group metrics by semantic meaning:

| Block | Typical Metrics |
|-------|----------------|
| Complexity | rfc, wmc, loc, cbo, dit |
| Churn | la, ld, lt, revisions, commits |
| Process | bugfix_count, past_defects, age |
| Entropy | CvsEntropy, CvsLogEntropy |

### Data-Driven Validation

1. Compute Spearman correlation matrix on training data
2. Build dissimilarity matrix: $D_{ij} = 1 - |C_{ij}|$
3. Hierarchical clustering (average linkage)

## 4. Stage 2: Coarse-Grained Explanation

For each block $B_k$, mask all features and measure probability drop:

$$\Delta_k = f(\mathbf{x}) - f(\mathbf{x}^{(B_k)})$$

Where $\mathbf{x}^{(B_k)}$ has block features replaced by reference values (median).

## 5. Stage 3: Fine-Grained Explanation

Select top-$K$ blocks by $|\Delta_k|$, then compute feature-level contributions:

$$\delta_j = f(\mathbf{x}) - f(\mathbf{x}^{(j)})$$

## 6. Stage 4: Counterfactual Generation

Find minimal changes to flip prediction:

1. Sort features by $|\delta_j|$
2. Greedy interpolation toward reference
3. Stop when $f(\mathbf{x}') < \tau$ (threshold)

## 7. API Reference

```python
from cofex import cofex_explanation_pipeline

result = cofex_explanation_pipeline(
    model=classifier,
    x=test_instance,
    X_train=training_data,
    feature_blocks={'Complexity': [0,1,2], 'Churn': [3,4,5]},
    K_blocks=2,
    flip_threshold=0.5
)

# Results
result['coarse']        # Block scores
result['fine']          # Feature scores per block
result['counterfactual'] # Minimal edit suggestion
```

## 8. Computational Complexity

- Coarse: $O(m \cdot T_{infer})$ where $m$ = number of blocks
- Fine: $O(\sum|B_k| \cdot T_{infer})$
- Counterfactual: $O(|\mathcal{F}| \cdot 10 \cdot T_{infer})$

Scales linearly with number of evaluated masks.
