"""Numeric helpers shared by the training and serving paths."""

from __future__ import annotations

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Map raw booster margins to probabilities.

    Models trained with a custom objective emit margins rather than
    probabilities, so both the training and the serving path need this.
    """
    clipped = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))
