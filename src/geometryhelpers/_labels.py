import numpy as np
import pandas as pd
import pyarrow as pa


def take_labels(labels: pd.Index, positions: np.ndarray, index: pd.Index) -> pd.Series:
    """Labels at positions, NA where the position is -1, as a Series with index.

    The Series is Arrow-backed, or of object dtype for labels that Arrow cannot
    hold (mixed types, MultiIndex).
    """
    missing = positions < 0
    try:
        if isinstance(labels, pd.MultiIndex):
            raise TypeError
        values = pa.array(labels, from_pandas=True)
        taken = values.take(pa.array(positions, mask=missing))
    except (pa.ArrowException, TypeError, ValueError):
        res = np.full(len(positions), None, dtype=object)
        res[~missing] = labels.to_numpy()[positions[~missing]]
        return pd.Series(res, index=index, dtype=object)
    return pd.Series(pd.arrays.ArrowExtensionArray(taken), index=index)
