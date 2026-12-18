"""CSV matrix writer shared by the ping fit outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def write_matrix(path: Path, matrix: np.ndarray, row_names: Iterable[str], col_names: Iterable[str]) -> None:
    pd.DataFrame(matrix, index=list(row_names), columns=list(col_names)).to_csv(path)
