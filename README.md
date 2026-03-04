# CoFEx: Coarse-to-Fine Explanation Framework for Black-box Defect Predictors

<p align="center">
  <img src="CoFEx.png" alt="CoFEx Framework" width="60%">
</p>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://www.python.org/)

## Overview

CoFEx is a **model-agnostic explanation framework** specifically designed for Software Defect Prediction (SDP). It provides hierarchical explanations that are semantically meaningful, stable, and actionable.

### Key Features

- **Coarse-to-Fine Hierarchy**: Explain predictions at block level first, then drill down to individual features
- **Semantic Block Partitioning**: Organize software metrics into meaningful groups (complexity, churn, process, entropy)
- **Dual-Track Validation**: Expert-defined blocks + correlation-based clustering for robustness
- **Counterfactual Generation**: Suggest minimal changes to flip defect predictions

## Why CoFEx?

Existing explanation methods (LIME, SHAP) suffer from critical weaknesses in SDP:

1. **Instability**: Software metrics are highly correlated; small perturbations can flip attributions
2. **Lack of Semantic Alignment**: Feature-level scores are disconnected from developer workflows  
3. **Limited Actionability**: Telling a developer "RFC matters" doesn't guide concrete improvements

CoFEx addresses these by providing explanations that are:
- **Faithful** to the model's predictions
- **Stable** under metric correlations
- **Semantically aligned** with software engineering concepts
- **Actionable** with concrete improvement suggestions

## Quick Start

```python
from cofex import CoFEx

# Initialize with your defect predictor
explainer = CoFEx(
    model=your_trained_model,
    X_train=training_data,
    feature_blocks={
        'complexity': [0, 1, 2, 3, 4],  # indices
        'churn': [5, 6, 7, 8],
        'process': [9, 10, 11, 12]
    }
)

# Explain a prediction
result = cofex_explanation_pipeline(
    model=your_trained_model,
    x=test_instance,
    X_train=training_data,
    feature_blocks={
        'complexity': [0, 1, 2, 3, 4],
        'churn': [5, 6, 7, 8],
        'process': [9, 10, 11, 12]
    }
)

print(result['coarse'])      # Block-level contributions
print(result['fine'])        # Feature-level attributions
print(result['counterfactual'])  # Actionable suggestions
```

## Installation

```bash
git clone https://github.com/your-repo/cofex.git
cd cofex
pip install -r requirements.txt
```

## Framework Overview

```
Input: Software Module (feature vector)
    │
    ▼
┌─────────────────────────────────────┐
│ 1. Feature Block Partitioning       │
│    - Expert-defined semantic blocks  │
│    - Correlation-based validation    │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│ 2. Coarse-Grained Explanation       │
│    - Mask each semantic block        │
│    - Measure probability drop       │
│    - Rank blocks by contribution    │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│ 3. Fine-Grained Explanation        │
│    - Select top-K blocks           │
│    - Mask individual features       │
│    - Attribute within blocks        │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│ 4. Counterfactual Generation        │
│    - Greedy feature interpolation   │
│    - Find minimal edit to flip      │
│    - Generate actionable suggestion │
└─────────────────────────────────────┘
    │
    ▼
Output: Interpretable Explanation
```

## Documentation

For detailed methodology, see [METHODOLOGY.md](METHODOLOGY.md)

## Requirements

```
numpy>=1.20.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
```

## Citation

```bibtex
@article{cofex2025,
  title={CoFEx: A Coarse-to-Fine Explanation Framework for Interpreting Black-box Defect Predictors},
  author={Ding, Yongchang and Li, Zhiqiang and Xin, Rongjong and Chen, Linjun and Peng, Rong and Jing, Xiao-Yuan},
  journal={arXiv preprint},
  year={2025}
}
```

## License

Apache License 2.0 - see [LICENSE](LICENSE)
