"""Track feature encoding.

v0 just standardizes the continuous audio features. This is the place for feature-engineering
work: skew transforms, feature weights, encodings for key/mode/time_signature, text embeddings.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class AudioFeatureEncoder:
    """Z-score the selected audio columns.

    Fit on the whole catalog. That doesn't leak anything: it uses no labels, and the catalog is
    known at serving time.
    """

    def __init__(self, columns: Sequence[str]):
        self.columns = list(columns)
        self.scaler = StandardScaler()

    def fit(self, tracks: pd.DataFrame) -> AudioFeatureEncoder:
        self.scaler.fit(self._matrix(tracks))
        return self

    def transform(self, tracks: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._matrix(tracks)).astype(np.float32)

    def _matrix(self, tracks: pd.DataFrame) -> np.ndarray:
        return tracks[self.columns].to_numpy(dtype=np.float64)
