"""Feature contract for the demo, shared across train / feature-store / serving.

Kept in one place so notebooks 01 (train), 02 (feature store), and 03 (servable
pyfunc) cannot drift on column names or dtypes.

Design choices from the design notes:
- One **StringType** join key (`entity_id`) — never a timestamp PK (sidesteps the
  Feature Store timestamp-PK serving-hang bug, the design notes).
- A handful of numeric features (12) with real signal, so the RandomForest is honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY_COL = "entity_id"
LABEL_COL = "label"
FEATURE_COLS = [f"feature_{i:02d}" for i in range(12)]


def make_dataframe(n_rows: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Deterministic synthetic dataset for a binary risk classifier.

    Returns a DataFrame with a StringType ``entity_id``, 12 numeric features, and a
    0/1 ``label`` that is a real (noisy) function of the features so the model learns.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_rows, len(FEATURE_COLS)))

    # A sparse linear signal + noise → logistic label. Enough signal for a useful AUC,
    # enough noise to stay realistic (not a trivially separable toy).
    weights = rng.standard_normal(len(FEATURE_COLS))
    weights[4:] *= 0.15  # only the first few features carry most of the signal
    logits = x @ weights + rng.normal(0, 0.5, n_rows)
    probs = 1.0 / (1.0 + np.exp(-logits))
    labels = (probs > 0.5).astype(int)

    df = pd.DataFrame(x, columns=FEATURE_COLS)
    df.insert(0, KEY_COL, [f"ent_{i:06d}" for i in range(n_rows)])
    df[LABEL_COL] = labels
    return df
