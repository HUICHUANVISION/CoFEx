# Datasets Documentation

This document describes the datasets included in this repository and used in the CoFEx paper.

## Overview

The CoFEx paper evaluates on publicly available benchmark datasets for Software Defect Prediction (SDP). This repository includes the **AEEEM benchmark** used in our main experiments.

## AEEEM Benchmark

The AEEEM (Affective and Emotional Software Engineering Metrics) benchmark comprises five open-source Java projects from the Eclipse ecosystem.

### Dataset Statistics

| Project | Description | #Instances | #Features | #Defects | Defect Rate |
|---------|-------------|------------|-----------|----------|-------------|
| EQ | Eclipse Equinox | 324 | 61 | ~36 | ~11% |
| JDT | Eclipse JDT Core | 997 | 61 | ~176 | ~18% |
| LC (Lucene) | Apache Lucene Core | 691 | 61 | ~64 | ~9% |
| ML (Mylyn) | Eclipse Mylyn | 1862 | 61 | ~245 | ~13% |
| PDE | Eclipse PDE UI | 1497 | 61 | ~209 | ~14% |

### Feature Categories

Each dataset contains 61 software metrics organized into semantic blocks:

#### 1. Complexity Metrics
Measures of code structural complexity:
- `rfc` (Response for Class)
- `wmc` (Weighted Methods per Class)
- `lcom` (Lack of Cohesion of Methods)
- `cbo` (Coupling Between Objects)
- `dit` (Depth of Inheritance Tree)
- `noc` (Number of Children)
- `loc` (Lines of Code)
- And others...

#### 2. Churn Metrics
Measures of code change activity:
- `la` (Lines Added)
- `ld` (Lines Deleted)
- `lt` (Lines of Code in File before Revision)
- `revisions`, `commits`
- `nd`, `ns`, `nf`
- And others...

#### 3. Process Metrics
Measures of development process:
- `bugfix_count`
- `past_defects`
- `age` (Age of File)
- `ndev` (Number of Developers)
- `exp` (Developer Experience)
- And others...

#### 4. Entropy Metrics
Measures of change distribution and code dispersion:
- `CvsEntropy`
- `CvsLogEntropy`
- `CvsLinEntropy`
- `CvsWEntropy`
- `CvsExpEntropy`

#### 5. Other/Historical
- Past bug information
- Defect density measures
- Project-specific metrics

### Label Column

Each dataset contains a binary defect label (column name varies by dataset):
- `bug` or `buggy` (1 = defective, 0 = clean)

The label indicates whether the module (typically a Java class) contained at least one defect reported in the issue tracking system.

### File Format

Datasets are provided in **ARFF format** (Attribute-Relation File Format), which is the standard format used by the WEKA machine learning workbench.

Example loading in Python:
```python
from scipy.io import arff
import pandas as pd

# Load ARFF
arr, meta = arff.loadarff('data/AEEEM/EQ.arff')
df = pd.DataFrame(arr)

# Convert bytes to string (if needed)
for c in df.columns:
    if df[c].dtype == 'object':
        df[c] = df[c].apply(lambda v: v.decode('utf-8') if isinstance(v, bytes) else v)

# Convert label to numeric
df['bug'] = df['bug'].astype(int)
```

### Data Source

The AEEEM benchmark was originally introduced in:

> D'Ambros, M., Lanza, M., & Robbes, R. (2012). Evaluating defect prediction approaches: a benchmark and an extensive comparison. Empirical Software Engineering, 17(4-5), 531-577.

The datasets are publicly available and widely used in SDP research.

## Data Usage

### Preprocessing

The `cofex_experiments.py` script automatically handles:
1. Loading ARFF files
2. Converting bytes to strings
3. Identifying label columns
4. Splitting into features (X) and labels (y)

### Feature Blocks

For CoFEx experiments, features are grouped into semantic blocks as described in the paper. See `cofex_experiments.py` for the block definitions used in our experiments.

## Reproducibility

To ensure reproducibility:
- We use the original AEEEM datasets without modification
- Random seeds are controlled (see experimental scripts)
- Train/test splits use 3-fold stratified cross-validation

## Additional Datasets

The paper also references other benchmark datasets (NASA, JIRA, PROMISE) which are publicly available from their respective sources. This repository includes AEEEM as the primary evaluation benchmark.

## Citation

If you use these datasets, please cite both the original AEEEM paper and the CoFEx paper:

```bibtex
@article{ambros2012evaluating,
  title={Evaluating defect prediction approaches: a benchmark and an extensive comparison},
  author={D'Ambros, Marco and Lanza, Michele and Robbes, Romain},
  journal={Empirical Software Engineering},
  volume={17},
  number={4-5},
  pages={531--577},
  year={2012}
}

@article{cofex2025,
  title={CoFEx: A Coarse-to-Fine Explanation Framework for Interpreting Black-box Defect Predictors},
  author={Ding, Yongchang and Li, Zhiqiang and Xin, Rongjong and Chen, Linjun and Peng, Rong and Jing, Xiao-Yuan},
  journal={Empirical Software Engineering},
  year={2025}
}
```
