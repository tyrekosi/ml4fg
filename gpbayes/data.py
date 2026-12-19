"""Dataset loading helpers."""
from __future__ import annotations

import pandas as pd

from .config import COUNTRY_TO_REGION
from .paths import FEATURES_PATH, SAMPLES_PATH


def load_dataset() -> pd.DataFrame:
    """Load merged samples + ancestry features with standardized region labels."""
    s = pd.read_parquet(SAMPLES_PATH).reset_index(drop=True)
    f = pd.read_parquet(FEATURES_PATH)
    d = pd.concat([s, f.drop(columns="gid")], axis=1)
    d["region"] = d["country"].str.strip().map(COUNTRY_TO_REGION).fillna("Other")
    return d
