# CoFEx: Coarse-to-Fine Explanation Framework for Black-box Defect Predictors

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://www.python.org/)

> This repository contains the implementation of CoFEx, a model-agnostic explanation framework for Software Defect Prediction (SDP), together with the benchmark datasets used in our empirical evaluation.

## Overview

CoFEx provides hierarchical explanations that are semantically meaningful, stable, and actionable:

- **Coarse-to-Fine Hierarchy**: Explain predictions at block level first, then drill down to individual features
- **Semantic Block Partitioning**: Organize software metrics into meaningful groups (complexity, churn, process, entropy)
- **Dual-Track Validation**: Expert-defined blocks + correlation-based clustering for robustness
- **Counterfactual Generation**: Suggest minimal changes to flip defect predictions

## Repository Structure

```
.
├── data/                       # Benchmark datasets
│   └── AEEEM/                  # AEEEM benchmark (EQ, JDT, LC, ML, PDE)
├── cofex/                      # Core CoFEx library
│   ├── __init__.py
│   └── cofex.py               # Main explanation pipeline
├── cofex_experiments.py       # Unified experimental pipeline (RQ1-RQ5)
├── model.py                   # Model implementations and wrappers
├── requirements.txt           # Python dependencies
├── METHODOLOGY.md             # Technical methodology details
├── DATASETS.md                # Dataset documentation
├── REPRODUCE.md               # Reproduction guide
└── README.md                  # This file
```

## Quick Start

### 1. Installation

```bash
git clone https://github.com/HUICHUANVISION/CoFEx.git
cd CoFEx
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- NumPy >= 1.20.0
- Pandas >= 1.3.0
- SciPy >= 1.7.0
- scikit-learn >= 1.0.0

Optional for baselines:
- SHAP >= 0.40.0
- LIME >= 0.2.0

### 2. Running Experiments

The repository includes the AEEEM benchmark datasets. To run experiments:

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF LR MLP \
  --seeds 3 \
  --cv 3 \
  --run RQ1 RQ2 RQ3 RQ5 \
  --explainers COFEX LIME SHAP ELI5 PDP
```

For RQ2 (stability evaluation with 30 perturbations):

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF \
  --seeds 3 \
  --cv 3 \
  --run RQ2 \
  --explainers COFEX \
  --repeats 30 \
  --noise 0.01
```

**Outputs** will be saved under `./artifacts/` by default.

### 3. Using CoFEx as a Library

```python
from cofex import cofex_explanation_pipeline

# Explain a prediction
result = cofex_explanation_pipeline(
    model=your_trained_model,
    x=test_instance,
    X_train=training_data,
    feature_blocks={
        'complexity': [0, 1, 2, 3, 4],
        'churn': [5, 6, 7, 8],
        'process': [9, 10, 11, 12]
    },
    K_blocks=2,
    flip_threshold=0.5
)

print(result['coarse'])       # Block-level contributions
print(result['fine'])         # Feature-level attributions
print(result['counterfactual'])  # Actionable suggestions
```

## Datasets

This repository includes the **AEEEM benchmark** used in the paper:

| Project | Description | #Instances | #Features |
|---------|-------------|------------|-----------|
| EQ | Eclipse Equinox | ~324 | 61 |
| JDT | Eclipse JDT Core | ~997 | 61 |
| LC | Apache Lucene | ~691 | 61 |
| ML | Mylyn | ~1862 | 61 |
| PDE | Eclipse PDE UI | ~1497 | 61 |

Each dataset contains 61 software metrics including complexity measures, churn indicators, entropy-based metrics, and defect-history features.

See [DATASETS.md](DATASETS.md) for detailed dataset documentation.

## Reproduction

To reproduce the experiments from the paper:

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run all RQs:**
   ```bash
   python cofex_experiments.py --dataset_dir ./data/AEEEM --models RF LR MLP --seeds 3 --cv 3 --run RQ1 RQ2 RQ3 RQ4 RQ5 --explainers COFEX LIME SHAP ELI5 PDP
   ```

3. **Check outputs:**
   - Results will be in `./artifacts/`
   - Each RQ has its own subdirectory (e.g., `artifacts/RQ1/`, `artifacts/RQ2/`)

See [REPRODUCE.md](REPRODUCE.md) for detailed reproduction instructions.

## Methodology

For technical details on the CoFEx framework, see [METHODOLOGY.md](METHODOLOGY.md).

## Citation

If you use this code or dataset, please cite:

```bibtex
@article{cofex2025,
  title={CoFEx: A Coarse-to-Fine Explanation Framework for Interpreting Black-box Defect Predictors},
  author={Ding, Yongchang and Li, Zhiqiang and Xin, Rongjong and Chen, Linjun and Peng, Rong and Jing, Xiao-Yuan},
  journal={Empirical Software Engineering},
  year={2025}
}
```

## License

Apache License 2.0 - see [LICENSE](LICENSE)

## Contact

For questions or issues, please open an issue on GitHub.
