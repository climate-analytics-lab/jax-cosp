"""Tests for jcosp.guarded: plain values, held derivatives, finite derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcosp import guarded

# The degenerate reservoir sizes every guarded function must differentiate
# through: exact zero, the float32 minimum normal, and the range in which a
# float64-sized floor leaves the plain derivative to overflow.
DEGENERATE = (0.0, 1e-38, 1e-30, 1e-25)
HOLD = 1e-6


def _jvp_vjp_all_ones(fn, *args):
    """All-ones jvp and vjp of ``fn`` under jit, in float32."""
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    tangents = tuple(jnp.ones_like(a) for a in args)
    _, tan = jax.jit(lambda a, t: jax.jvp(fn, a, t))(args, tangents)
    out, vjp = jax.jit(lambda a: jax.vjp(fn, *a))(args)
    cot = vjp(jnp.ones_like(out))
    return tan, cot


def _all_finite(*xs):
    return all(bool(jnp.all(jnp.isfinite(x))) for x in xs)


def _old_division_rule():
    """Report whether jax differentiates ``x / y`` through ``y ** -2``."""
    version = tuple(int(p) for p in jax.__version__.split(".")[:3])
    return version < (0, 12, 1)


@pytest.mark.parametrize("d", (1e-30, 1e-25, HOLD, 1e-3, 5.0))
def test_stable_divide_derivative_is_finite_and_exact(d):
    # A numerator proportional to the denominator keeps the ratio O(1), so the
    # true derivative (dn - q dd) / d is representable far below the 1e-19 at
    # which jax's own rule overflows.
    n = 0.5 * np.float32(d)
    tan, cot = _jvp_vjp_all_ones(guarded.stable_divide, n, d)
    assert _all_finite(tan, *cot)
    q = 0.5
    np.testing.assert_allclose(tan, (1.0 - q) / d, rtol=1e-5)
    np.testing.assert_allclose(cot[0], 1.0 / d, rtol=1e-5)
    np.testing.assert_allclose(cot[1], -q / d, rtol=1e-5)


def test_stable_divide_second_derivative_is_finite():
    f = lambda n, d: guarded.stable_divide(n, d)
    h = jax.grad(jax.grad(f, argnums=1), argnums=1)(jnp.float32(2.0), jnp.float32(0.5))
    np.testing.assert_allclose(h, 2 * 2.0 / 0.5**3, rtol=1e-5)


def test_stable_divide_negative_control_plain_division():
    """The plain quotient's derivative overflows on jax before 0.12.1."""
    plain = lambda n, d: n / d
    _, cot = _jvp_vjp_all_ones(plain, 0.5e-25, 1e-25)
    if _old_division_rule():
        assert not _all_finite(*cot)
    _, cot_stable = _jvp_vjp_all_ones(guarded.stable_divide, 0.5e-25, 1e-25)
    assert _all_finite(*cot_stable)


@pytest.mark.parametrize("d", DEGENERATE + (1e-12, HOLD, 1e-3, 5.0))
def test_clamped_divide(d):
    n = np.float32(0.7)
    plain = lambda n, d: n / jnp.maximum(d, 1e-30)
    fn = lambda n, d: guarded.clamped_divide(n, d, floor=1e-30, hold=HOLD)
    d32 = jnp.float32(d)
    np.testing.assert_array_equal(fn(n, d32), plain(n, d32))
    tan, cot = _jvp_vjp_all_ones(fn, n, d)
    assert _all_finite(tan, *cot)
    if d <= HOLD:
        assert float(tan) == 0.0 and all(float(c) == 0.0 for c in cot)
    else:
        np.testing.assert_allclose(cot[1], -n / d**2, rtol=1e-4)
        np.testing.assert_allclose(cot[0], 1.0 / d, rtol=1e-4)


def test_clamped_divide_negative_control():
    """The floored quotient the code used to have carries the 1/d slope."""
    plain = lambda n, d: n / jnp.maximum(d, 1e-30)
    tan, cot = _jvp_vjp_all_ones(plain, 0.7, 1e-25)
    assert float(cot[0]) >= 1e24 or not _all_finite(tan, *cot)
    fn = lambda n, d: guarded.clamped_divide(n, d, floor=1e-30, hold=HOLD)
    tan, cot = _jvp_vjp_all_ones(fn, 0.7, 1e-25)
    assert float(cot[0]) == 0.0


@pytest.mark.parametrize("d", DEGENERATE + (HOLD, 1e-3, 5.0))
def test_masked_divide(d):
    n = np.float32(0.7)
    plain = lambda n, d: jnp.where(d > 0.0, n / jnp.where(d > 0.0, d, 1.0), -9.0)
    fn = lambda n, d: guarded.masked_divide(n, d, hold=HOLD, fill=-9.0)
    d32 = jnp.float32(d)
    np.testing.assert_array_equal(fn(n, d32), plain(n, d32))
    tan, cot = _jvp_vjp_all_ones(fn, n, d)
    assert _all_finite(tan, *cot)
    if d <= HOLD:
        assert float(tan) == 0.0 and all(float(c) == 0.0 for c in cot)


def test_masked_divide_floor_band_keeps_value_and_holds_derivative():
    fn = lambda n, d: guarded.masked_divide(n, d, floor=1e-9, hold=1e-6, fill=7.0)
    n = jnp.float32(2.0)
    assert float(fn(n, jnp.float32(1e-10))) == 7.0
    assert float(fn(n, jnp.float32(1e-7))) == pytest.approx(2.0 / 1e-7, rel=1e-5)
    tan, cot = _jvp_vjp_all_ones(fn, 2.0, 1e-7)
    assert _all_finite(tan, *cot) and float(tan) == 0.0


@pytest.mark.parametrize("d", (-5.0, -1e-3, -1e-9, 1e-12, 1e-9, 1e-3, 5.0))
def test_signed_divide(d):
    fn = lambda n, d: guarded.signed_divide(n, d, hold=1e-8)
    n = np.float32(0.7)
    d32 = jnp.float32(d)
    np.testing.assert_array_equal(fn(n, d32), n / d32)
    tan, cot = _jvp_vjp_all_ones(fn, n, d)
    assert _all_finite(tan, *cot)
    if abs(d) <= 1e-8:
        assert float(tan) == 0.0
    else:
        np.testing.assert_allclose(cot[1], -n / d**2, rtol=1e-4)


@pytest.mark.parametrize("x", DEGENERATE + (1e-12, 1e-6, 1e-3, 4.0))
def test_guarded_sqrt(x):
    fn = lambda x: guarded.guarded_sqrt(x, floor=1e-30, hold=1e-9)
    plain = lambda x: jnp.sqrt(jnp.maximum(x, 1e-30))
    x32 = jnp.float32(x)
    np.testing.assert_array_equal(fn(x32), plain(x32))
    tan, cot = _jvp_vjp_all_ones(fn, x)
    assert _all_finite(tan, *cot)
    if x <= 1e-9:
        assert float(tan) == 0.0
    else:
        np.testing.assert_allclose(tan, 0.5 / np.sqrt(x), rtol=1e-4)


def test_guarded_sqrt_negative_control():
    plain = lambda x: jnp.sqrt(jnp.maximum(x, 1e-30))
    tan, _ = _jvp_vjp_all_ones(plain, 1e-28)
    assert float(tan) == 0.0 or float(tan) > 1e13  # tie passes 1/(2 sqrt(1e-30))
    tan, _ = _jvp_vjp_all_ones(lambda x: jnp.sqrt(x), 0.0)
    assert not np.isfinite(float(tan))


@pytest.mark.parametrize("x", DEGENERATE + (1e-12, 1e-6, 1e-3, 4.0))
def test_guarded_power(x):
    fn = lambda x: guarded.guarded_power(x, 0.4, floor=1e-30, hold=1e-9)
    plain = lambda x: jnp.maximum(x, 1e-30) ** 0.4
    x32 = jnp.float32(x)
    np.testing.assert_array_equal(fn(x32), plain(x32))
    tan, cot = _jvp_vjp_all_ones(fn, x)
    assert _all_finite(tan, *cot)
    if x <= 1e-9:
        assert float(tan) == 0.0
    else:
        np.testing.assert_allclose(tan, 0.4 * x ** -0.6, rtol=1e-4)


def test_guarded_power_negative_exponent_and_traced_exponent():
    fn = lambda x, e: guarded.guarded_power(x, e, floor=1e-30, hold=1e-9)
    tan, cot = _jvp_vjp_all_ones(fn, 1e-25, -0.5)
    assert _all_finite(tan, *cot)
    tan, cot = _jvp_vjp_all_ones(fn, 2.0, 0.5)
    np.testing.assert_allclose(cot[1], np.log(2.0) * 2.0**0.5, rtol=1e-4)


@pytest.mark.parametrize("base", (None, 10))
@pytest.mark.parametrize("x", DEGENERATE + (1e-12, 1e-6, 1e-3, 4.0))
def test_guarded_log(x, base):
    fn = lambda x: guarded.guarded_log(x, floor=1e-30, hold=1e-9, base=base)
    log = jnp.log if base is None else jnp.log10
    plain = lambda x: log(jnp.maximum(x, 1e-30))
    x32 = jnp.float32(x)
    np.testing.assert_array_equal(fn(x32), plain(x32))
    tan, cot = _jvp_vjp_all_ones(fn, x)
    assert _all_finite(tan, *cot)
    if x <= 1e-9:
        assert float(tan) == 0.0
    else:
        scale = 1.0 if base is None else 1.0 / np.log(10.0)
        np.testing.assert_allclose(tan, scale / x, rtol=1e-4)


def test_guarded_log_negative_control():
    plain = lambda x: jnp.log(jnp.maximum(x, 1e-30))
    tan, _ = _jvp_vjp_all_ones(plain, 1e-28)
    assert float(tan) >= 1e27  # the 1/x slope just above the floor
    tan, _ = _jvp_vjp_all_ones(plain, 1e-20)
    assert float(tan) >= 1e19  # the 1/x slope the hold removes
    tan, _ = _jvp_vjp_all_ones(lambda x: guarded.guarded_log(x, floor=1e-30, hold=1e-9), 1e-20)
    assert float(tan) == 0.0


def test_hold_below_floor_is_refused():
    with pytest.raises(ValueError):
        guarded.clamped_divide(1.0, 1.0, floor=1e-6, hold=1e-9)
    with pytest.raises(ValueError):
        guarded.guarded_log(1.0, floor=1e-6, hold=1e-9)
    with pytest.raises(ValueError):
        guarded.guarded_log(1.0, floor=1e-6, base=2)


def test_broadcasting_and_array_floors():
    n = jnp.ones((3, 1), jnp.float32)
    d = jnp.array([[0.0, 1e-30, 1e-3, 1.0]], jnp.float32)
    floor = jnp.array([[1e-30]], jnp.float32)
    out = guarded.clamped_divide(n, d, floor=floor, hold=floor * 1e3)
    assert out.shape == (3, 4)
    assert _all_finite(out)
