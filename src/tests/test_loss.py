"""Regression checks for stable evaluation of the smooth pseudo-Huber loss."""

import math
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sax import huber_loss


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_huber_small_residual_retains_nonzero_loss(dtype: type) -> None:
    error = 1e-5 if dtype == jnp.float32 else 1e-10
    residual = jnp.array([error], dtype=dtype)
    actual_error = float(residual[0])
    delta = 0.5
    expected = actual_error**2 / (math.hypot(1.0, actual_error / delta) + 1.0)
    actual = huber_loss(residual, jnp.zeros_like(residual), delta)
    assert float(actual) > 0
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_huber_large_finite_residual(dtype: type) -> None:
    residual = jnp.array([1e20 if dtype == jnp.float32 else 1e200], dtype=dtype)
    expected = float(residual[0]) * 0.5
    actual = huber_loss(residual, jnp.zeros_like(residual))
    assert np.isfinite(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("error", [0.0, 1e-5, 0.5, 3.0])
def test_huber_jitted_value_and_gradient(error: float) -> None:
    delta = 0.5

    @jax.jit
    def loss(value: jax.Array) -> jax.Array:
        return cast(jax.Array, huber_loss(jnp.array([value]), jnp.array([0.0]), delta))

    value = jnp.asarray(error, dtype=jnp.float32)
    actual, gradient = jax.value_and_grad(loss)(value)
    expected = error**2 / (math.hypot(1.0, error / delta) + 1.0)
    expected_gradient = error / math.hypot(1.0, error / delta)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-6, atol=0)


def test_huber_complex_residual() -> None:
    x = jnp.array([1e-5 + 2e-5j, -3e-5j], dtype=jnp.complex64)
    magnitudes = np.abs(np.asarray(x, dtype=np.complex128))
    delta = 0.5
    expected = np.mean(magnitudes**2 / (np.hypot(1.0, magnitudes / delta) + 1.0))
    np.testing.assert_allclose(
        huber_loss(x, jnp.zeros_like(x)), expected, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("delta", [1e-20, 1e20])
def test_huber_extreme_delta_preserves_finite_result(delta: float) -> None:
    error = 0.75
    expected = error * (error / (math.hypot(1.0, error / delta) + 1.0))
    actual = huber_loss(
        jnp.array([error], dtype=jnp.float32), jnp.zeros(1, dtype=jnp.float32), delta
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


def test_huber_zero_delta_retains_undefined_result() -> None:
    actual = huber_loss(jnp.array([1.0]), jnp.array([0.0]), 0.0)
    assert np.isnan(actual)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_huber_large_residual_gradient(dtype: type) -> None:
    value = jnp.asarray(1e20 if dtype == jnp.float32 else 1e200, dtype=dtype)

    def loss(x: jax.Array) -> jax.Array:
        return cast(jax.Array, huber_loss(x, jnp.asarray(0, dtype=dtype)))

    gradient = jax.grad(loss)(value)
    np.testing.assert_allclose(gradient, 0.5, rtol=1e-6, atol=0)


def test_huber_complex_gradient_at_zero() -> None:
    value = jnp.asarray(0j, dtype=jnp.complex64)

    def loss(x: jax.Array) -> jax.Array:
        return cast(jax.Array, huber_loss(x, value))

    np.testing.assert_array_equal(jax.grad(loss)(value), 0j)
