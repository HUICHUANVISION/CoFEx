# Reproduction Guide

This guide explains how to reproduce the experiments reported in the CoFEx paper.

## Prerequisites

- Python 3.8 or higher
- Sufficient disk space for outputs (~1GB recommended)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/HUICHUANVISION/CoFEx.git
cd CoFEx
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Reproduction

To reproduce all main experiments (RQ1-RQ5):

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF LR MLP \
  --seeds 3 \
  --cv 3 \
  --run RQ1 RQ2 RQ3 RQ4 RQ5 \
  --explainers COFEX LIME SHAP ELI5 PDP
```

This will run experiments for:
- **RQ1**: Feature/block identification effectiveness
- **RQ2**: Stability under perturbations
- **RQ3**: Counterfactual generation
- **RQ4**: Ablation study
- **RQ5**: Cross-model consistency

## Detailed RQ-by-RQ Reproduction

### RQ1: Feature and Block Identification

Evaluates whether CoFEx correctly identifies influential features and blocks.

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF LR MLP \
  --seeds 3 \
  --cv 3 \
  --run RQ1 \
  --explainers COFEX LIME SHAP ELI5 PDP
```

**Outputs:**
- Global importance scores for each method
- Top-k feature rankings
- Jaccard similarity between methods

### RQ2: Stability and Robustness

Evaluates explanation stability under input perturbations.

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF \
  --seeds 3 \
  --cv 3 \
  --run RQ2 \
  --explainers COFEX LIME SHAP ELI5 PDP \
  --repeats 30 \
  --noise 0.01
```

**Key Parameters:**
- `--repeats 30`: Number of perturbation repetitions
- `--noise 0.01`: Gaussian noise standard deviation (as fraction of feature std)

**Outputs:**
- Stability metrics (Jaccard similarity across runs)
- Faithfulness metrics (sufficiency, comprehensiveness)

### RQ3: Counterfactual Explanations

Evaluates the quality of counterfactual suggestions.

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF LR MLP \
  --seeds 3 \
  --cv 3 \
  --run RQ3 \
  --explainers COFEX Wachter GrowingSpheres DiCE
```

**Outputs:**
- Success rate of counterfactual generation
- Actionability metrics (L1, L2, #changed features)
- Generated counterfactuals for each instance

### RQ4: Ablation Study

Evaluates the contribution of CoFEx's architectural components.

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF \
  --seeds 3 \
  --cv 3 \
  --run RQ4 \
  --explainers COFEX
```

This runs:
- CoFEx-Full (complete model)
- CoFEx without fine-grained path
- CoFEx without counterfactual path
- Random baselines

**Outputs:**
- Faithfulness comparison across variants
- Sufficiency and comprehensiveness metrics

### RQ5: Model-Agnostic Consistency

Evaluates consistency of explanations across different classifiers.

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF LR MLP \
  --seeds 3 \
  --cv 3 \
  --run RQ5 \
  --explainers COFEX LIME SHAP ELI5 PDP
```

**Outputs:**
- Cross-model Jaccard similarity
- Consistency metrics across classifier families

## Output Structure

After running experiments, outputs are organized as:

```
artifacts/
├── RQ1/
│   ├── {dataset}/
│   │   ├── model={model}/
│   │   │   ├── seed={seed}/
│   │   │   │   ├── fold={fold}/
│   │   │   │   │   ├── global_importance.json
│   │   │   │   │   └── ...
├── RQ2/
│   ├── {dataset}/
│   │   ├── stability_results.json
│   │   └── faithfulness_results.json
├── RQ3/
│   ├── {dataset}/
│   │   └── counterfactual_results.json
├── RQ4/
│   └── ablation_results.json
└── RQ5/
    └── cross_model_consistency.json
```

## Computational Requirements

Approximate runtime on a modern laptop (8 cores):

| RQ | Runtime (all datasets) |
|----|------------------------|
| RQ1 | ~2-3 hours |
| RQ2 | ~4-6 hours (with 30 repeats) |
| RQ3 | ~2-3 hours |
| RQ4 | ~1-2 hours |
| RQ5 | ~2-3 hours |

**Total:** ~10-15 hours for complete reproduction

## Troubleshooting

### Out of Memory

If you encounter memory issues:
- Reduce `--seeds` (e.g., from 3 to 1)
- Process datasets one at a time
- Close other applications

### Missing Dependencies

If SHAP or LIME installation fails:
```bash
pip install shap lime --no-cache-dir
```

Or run without these baselines:
```bash
python cofex_experiments.py ... --explainers COFEX ELI5 PDP
```

### Dataset Not Found

Ensure the dataset directory path is correct:
```bash
ls ./data/AEEEM/*.arff
```

Should show: `EQ.arff`, `JDT.arff`, `Lucene.arff`, `Mylyn.arff`, `PDE.arff`

## Verification

To verify your reproduction:

1. Check that outputs are generated for all datasets
2. Compare key metrics (e.g., CoFEx vs SHAP Jaccard ~0.73 in RQ1)
3. Verify stability scores are consistent (CoFEx block Jaccard ~0.92 in RQ2)

See the paper for expected value ranges.

## Customization

### Using Different Datasets

To use your own dataset:
1. Place ARFF or CSV files in a directory
2. Update `--dataset_dir` to point to your directory
3. Ensure label column follows naming conventions (see DATASETS.md)

### Adjusting Parameters

Key parameters you can modify:
- `--seeds`: Number of random seeds (default: 3)
- `--cv`: Number of cross-validation folds (default: 3)
- `--noise`: Perturbation noise level (default: 0.01)
- `--repeats`: Number of stability repetitions (default: 30)

### Running Single Dataset

```bash
python cofex_experiments.py \
  --dataset_dir ./data/AEEEM \
  --models RF \
  --seeds 1 \
  --cv 3 \
  --run RQ1 \
  --explainers COFEX
```

This runs only on the first dataset found, with 1 seed, for quick testing.

## Contact

For reproduction issues, please open an issue on GitHub with:
- Your Python version
- Error messages
- Command you ran
