"""Port renaming must not silently collapse distinct physical channels."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax


def _matrix(value: float = 1.0) -> sax.SDict:
    return {
        ("in", "out"): jnp.asarray(value),
        ("out", "in"): jnp.asarray(2.0 * value),
        ("in", "in"): jnp.asarray(0.2),
        ("out", "out"): jnp.asarray(0.7),
    }


@pytest.mark.parametrize("convert", [sax.sdict, sax.scoo, sax.sdense])
def test_rename_ports_rejects_two_existing_ports_mapping_to_one(
    convert: Callable[[sax.SDict], sax.SType],
) -> None:
    original = convert(_matrix())
    with pytest.raises(ValueError, match="same new port"):
        sax.rename_ports(original, {"in": "common", "out": "common"})


@pytest.mark.parametrize("convert", [sax.sdict, sax.scoo, sax.sdense])
def test_rename_ports_swap_preserves_direction_and_indices(
    convert: Callable[[sax.SDict], sax.SType],
) -> None:
    original = _matrix()
    expected = {
        ("out" if a == "in" else "in", "out" if b == "in" else "in"): v
        for (a, b), v in original.items()
    }
    actual = sax.sdict(sax.rename_ports(convert(original), {"in": "out", "out": "in"}))
    assert set(actual) == set(expected)
    for key, val in expected.items():
        np.testing.assert_allclose(actual[key], val)


def test_rename_ports_wrapped_model_validates_and_retains_gradients() -> None:
    bad = sax.rename_ports(_matrix, {"in": "common", "out": "common"})
    with pytest.raises(ValueError, match="same new port"):
        bad()

    good = sax.rename_ports(_matrix, {"in": "p1", "out": "p2"})
    evaluate = jax.jit(lambda v: sax.sdict(good(value=v))["p2", "p1"])
    np.testing.assert_allclose(evaluate(3.0), 6.0)
    np.testing.assert_allclose(jax.grad(evaluate)(3.0), 2.0)
