"""
CoFEx: Coarse-to-Fine Explanation Framework for Black-box Defect Predictors
"""

from .cofex import cofex_explanation_pipeline, build_feature_blocks

__version__ = "1.0.0"
__author__ = "Ding et al."

__all__ = ["cofex_explanation_pipeline", "build_feature_blocks"]
