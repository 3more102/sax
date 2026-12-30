from itertools import permutations

import pandas as pd
import pytest

from sax.utils import wide_to_tidy


def test_wide_to_tidy_independent_component_order() -> None:
    raw = pd.DataFrame(
        {
            "wl": [1.5, 1.5, 1.6],
            "Re S11": [1.0, 2.0, 3.0],
            "Re S12": [4.0, 5.0, 6.0],
            "Re S21": [7.0, 8.0, 9.0],
            "Im S11": [-1.0, -2.0, -3.0],
            "Im S12": [-4.0, -5.0, -6.0],
            "Im S21": [-7.0, -8.0, -9.0],
        }
    )
    re_cols = ["Re S11", "Re S12", "Re S21"]
    im_cols = ["Im S11", "Im S12", "Im S21"]
    for re_order in permutations(re_cols):
        for im_order in permutations(im_cols):
            result = wide_to_tidy(raw[["wl", *re_order, *im_order]].copy())
            assert result["im"].tolist() == (-result["re"]).tolist()


@pytest.mark.parametrize(
    "imaginary",
    [
        ["Im S12", "Im S22"],
        ["Im S11", "Im S11 copy"],
        ["Im S11"],
    ],
)
def test_wide_to_tidy_rejects_unpaired_channels(imaginary: list[str]) -> None:
    raw = pd.DataFrame({"wl": [1.5], "Re S11": [1.0], "Re S12": [2.0]})
    for col in imaginary:
        raw[col] = 3.0
    with pytest.raises(ValueError, match="S-parameter"):
        wide_to_tidy(raw)


def test_wide_to_tidy_rejects_normalized_duplicate_columns() -> None:
    raw = pd.DataFrame(
        [[1.5, 1.0, 2.0, 3.0]], columns=["wl", "Re S11", "re_s11", "Im S11"]
    )
    with pytest.raises(ValueError, match=r"S-parameter.*unique"):
        wide_to_tidy(raw)
