"""Exercise parameter renaming together with the wrapped model's contract."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax


def _model(length: float = 2.0, width: float = 3.0, height: float = 5.0) -> sax.SDict:
    return {("a", "b"): jnp.asarray(length + 10 * width + 100 * height)}


@pytest.mark.parametrize(
    "mapping",
    [
        {"length": "width"},
        {"width": "length"},
        {"height": "width"},
        {"length": "depth", "height": "width"},
    ],
)
def test_rename_parameters_rejects_collision_with_untouched_parameter(
    mapping: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="Multiple old names"):
        sax.rename_params(_model, mapping)
    assert sax.get_settings(_model) == {"length": 2.0, "width": 3.0, "height": 5.0}


def test_rename_parameters_existing_explicit_collision_still_rejected() -> None:
    with pytest.raises(ValueError, match="Multiple old names"):
        sax.rename_params(_model, {"length": "new", "width": "new"})


def test_rename_parameters_keeps_swap_and_partial_rename() -> None:
    renamed = sax.rename_params(_model, {"length": "width", "width": "length"})
    assert list(inspect.signature(renamed).parameters) == ["width", "length", "height"]
    assert sax.get_settings(renamed) == {"width": 2.0, "length": 3.0, "height": 5.0}
    np.testing.assert_equal(renamed(), _model())
    np.testing.assert_allclose(renamed(width=7.0, length=11.0)["a", "b"], 617.0)

    partial = sax.rename_params(_model, {"length": "distance"})
    assert sax.get_settings(partial) == {"distance": 2.0, "width": 3.0, "height": 5.0}
    evaluate = jax.jit(lambda d: partial(distance=d)["a", "b"])
    np.testing.assert_allclose(evaluate(4.0), 534.0)
    np.testing.assert_allclose(jax.grad(evaluate)(4.0), 1.0)
