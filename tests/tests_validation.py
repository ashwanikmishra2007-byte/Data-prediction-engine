
import pandas as pd
import numpy as np

from Data_ingestion.validation import get_valid_values


def test_get_valid_values():
    series = pd.Series([
        10, 20, 30, np.nan, 40,
        np.inf, 50, -np.inf, 60
    ])

    result = get_valid_values(series)

    expected = pd.Series([10, 20, 30, 40, 50, 60])

    pd.testing.assert_series_equal(
        result.reset_index(drop=True),
        expected,
        check_dtype=False
    )

