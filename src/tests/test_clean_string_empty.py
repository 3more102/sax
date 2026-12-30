import pytest

from sax.utils import clean_string


@pytest.mark.parametrize(
    ("text", "kwargs"),
    [
        ("", {}),
        ("   ", {}),
        ("\t\n", {}),
        ("...", {"dot": ""}),
        ("---", {"minus": ""}),
        ("***", {"other": ""}),
        (" .-! ", {"dot": "", "minus": "", "other": ""}),
    ],
)
def test_clean_string_rejects_empty_identifier(
    text: str, kwargs: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="valid python identifier"):
        clean_string(text, **kwargs)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" 2x ", "_2x"),
        ("a.b-c", "apbmc"),
        ("!", "_"),
        ("Already_ok", "Already_ok"),
    ],
)
def test_clean_string_valid_identifier(text: str, expected: str) -> None:
    assert clean_string(text) == expected
