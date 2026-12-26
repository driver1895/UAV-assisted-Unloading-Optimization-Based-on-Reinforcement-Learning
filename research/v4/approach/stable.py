"""Numerical reference for running a public observation through the height network."""

import numpy as np
from ..dynamic.height import Correction


class RowCorrection(Correction):
    """Use fixed reductions and double accumulators, casting back to policy precision."""

    def predict(self, x):
        v = ((x - self.mu) / self.sd).clip(-6, 6).astype(np.float64)
        for j, (w, b) in enumerate(self.layers):
            v = np.einsum("bi,ij->bj", v, w, optimize=False) + b
            if j < 2:
                v = np.tanh(v)
        return v[:, 0].clip(-1.2, 1.2).astype("f")
