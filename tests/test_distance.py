import numpy as np
import pandas as pd

from geometryhelpers import geographic_distance


def test_geographic_distance_uses_wgs84_geodesic_distance():
    result = geographic_distance([0], [0], [0], [180])

    np.testing.assert_allclose(result, [20003931.4586], rtol=1e-8)


def test_geographic_distance_preserves_series_index():
    result = geographic_distance(
        pd.Series([48.8566], index=["paris"]),
        pd.Series([2.3522], index=["paris"]),
        pd.Series([51.5074], index=["london"]),
        pd.Series([-0.1278], index=["london"]),
    )

    assert result.index.tolist() == ["paris"]
    assert result.iloc[0] == result.iloc[0]
