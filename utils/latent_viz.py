"""2D projection for latent visualization (PCA)."""

from __future__ import annotations

from typing import List

import numpy as np


def project_2d(vectors: List[np.ndarray]) -> List[List[float]]:
    if not vectors:
        return [[0.0, 0.0]]
    mat = np.stack([v.astype(np.float64) for v in vectors], axis=0)
    mat = mat - mat.mean(axis=0, keepdims=True)
    if mat.shape[0] < 2:
        return [[float(mat[0, 0]), float(mat[0, min(1, mat.shape[1] - 1)])]]
    u, s, _vt = np.linalg.svd(mat, full_matrices=False)
    comp = u[:, :2] * s[:2]
    return [[float(x), float(y)] for x, y in comp]
