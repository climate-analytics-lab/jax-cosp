"""Singular elementary operations whose derivative stays finite.

A simulator that divides by, takes roots, powers and logarithms of, hydrometeor
amounts meets quantities that are legitimately zero or vanishingly small: the
precipitation flux of a dry layer, the condensate of a clear subcolumn, the
optical depth of a layer nothing has scattered in. The forward code survives
these with a floor or a mask. The derivative does not:

* AD differentiates the branch a ``jnp.where`` or ``jnp.clip`` discards and
  applies the mask afterwards, so an infinite local derivative on the
  discarded branch meets a zero and becomes ``nan``.
* An intensive property of a near-empty reservoir (a ratio of two tiny
  numbers, a radius from a tiny flux) has a derivative proportional to one
  over the reservoir. That derivative is real but has no bearing on any
  output, which is weighted by the reservoir; carried through a few more
  operations in float32 it overflows, and the overflow is what the
  calibration sees.

Every function here has the same two-part contract. The **value** is what the
plain floored or masked expression returns: the same arithmetic on the same
numbers. The **derivative** is the true derivative where the argument is above
a ``hold`` threshold and exactly zero at and below it: an intensive property of
an empty reservoir is treated as a constant. ``hold`` is a physical statement
(below this the reservoir is empty for the purposes of the simulator, far under
anything a radar or lidar can detect), chosen per call site and never from the
float format; it is at least the forward ``floor`` it accompanies, so that
above ``hold`` the value is the unfloored expression and its derivative is the
derivative of what is returned. The singular operation is evaluated on a benign
argument wherever the result is held, so neither AD mode forms the singular
derivative, and the held value is computed from ``stop_gradient`` inputs.

Quotients are differentiated by :func:`stable_divide`, not by JAX's own
division rule. JAX before 0.12.1 differentiates ``x / y`` through
``y ** -2``, which overflows float32 to ``inf`` for ``|y| < 1.08e-19`` (and
underflows to 0 above ``1.8e19``) although ``x / y`` is representable; the
rule here, ``(dx - (x / y) * dy) / y``, needs only ``1 / y``.

All functions broadcast numpy-style.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["stable_divide", "clamped_divide", "masked_divide", "signed_divide",
           "guarded_sqrt", "guarded_power", "guarded_log"]


@jax.custom_jvp
def stable_divide(numerator, denominator):
    """``numerator / denominator`` differentiated without ``denominator ** -2``.

    The value is the plain quotient. The derivative is its true derivative,
    ``d(n/d) = (dn - (n/d) dd) / d``. The caller keeps the denominator away
    from zero; nothing is masked here.
    """
    return numerator / denominator


@stable_divide.defjvp
def _stable_divide_jvp(primals, tangents):
    numerator, denominator = primals
    d_numerator, d_denominator = tangents
    # The value comes from ``stable_divide`` so that differentiating twice
    # meets this rule again.
    ratio = stable_divide(numerator, denominator)
    return ratio, (d_numerator - ratio * d_denominator) / denominator


def _check_thresholds(floor, hold):
    """Refuse a static ``hold`` below a static ``floor``."""
    if (isinstance(floor, (int, float)) and isinstance(hold, (int, float))
            and hold < floor):
        raise ValueError(
            f"hold ({hold}) must be at least floor ({floor}): between the two "
            f"the value would be floored while its derivative was taken "
            f"unfloored.")


def clamped_divide(numerator, denominator, *, floor, hold=None):
    """``numerator / maximum(denominator, floor)`` with the derivative held below ``hold``.

    For a non-negative denominator that the forward code floors. The value is
    the floored quotient everywhere; the derivative with respect to both
    arguments is that of ``numerator / denominator`` where
    ``denominator > hold`` and zero elsewhere. ``floor`` and ``hold`` may be
    arrays that broadcast against the denominator; ``hold`` is ``floor`` by
    default and must be at least ``floor``.
    """
    hold = floor if hold is None else hold
    _check_thresholds(floor, hold)
    live = denominator > hold
    quotient = stable_divide(numerator, jnp.where(live, denominator, 1.0))
    held = (lax.stop_gradient(numerator)
            / jnp.maximum(lax.stop_gradient(denominator), floor))
    return jnp.where(live, quotient, held)


def masked_divide(numerator, denominator, *, floor=0.0, hold=None, fill=0.0):
    """``numerator / denominator`` where ``denominator > floor``, ``fill`` elsewhere.

    For a non-negative denominator that the forward code masks. The derivative
    with respect to both arguments is that of the quotient where
    ``denominator > hold`` and zero elsewhere, including in the band between
    ``floor`` and ``hold``, where the value is still the quotient.
    """
    hold = floor if hold is None else hold
    _check_thresholds(floor, hold)
    live = denominator > hold
    quotient = stable_divide(numerator, jnp.where(live, denominator, 1.0))
    frozen_den = lax.stop_gradient(denominator)
    unmasked = frozen_den > floor
    held = jnp.where(
        unmasked,
        lax.stop_gradient(numerator) / jnp.where(unmasked, frozen_den, 1.0),
        lax.stop_gradient(fill))
    return jnp.where(live, quotient, held)


def signed_divide(numerator, denominator, *, hold):
    """``numerator / denominator`` for a denominator of either sign, held at ``|d| <= hold``.

    The value is the plain quotient (so a zero denominator gives what the
    plain division gives: callers that must not see that pass a benign
    denominator). The derivative with respect to both arguments is that of the
    quotient where ``|denominator| > hold`` and zero elsewhere.
    """
    live = jnp.abs(denominator) > hold
    quotient = stable_divide(numerator, jnp.where(live, denominator, 1.0))
    held = lax.stop_gradient(numerator) / lax.stop_gradient(denominator)
    return jnp.where(live, quotient, held)


def guarded_sqrt(x, *, floor=0.0, hold=None):
    """``sqrt(maximum(x, floor))`` with the derivative held at and below ``hold``.

    ``sqrt`` has an infinite slope at zero, and ``sqrt(maximum(x, floor))``
    does not remove it: the tie at the floor still passes a large slope.
    ``hold`` is ``floor`` by default and must be at least ``floor``.
    """
    hold = floor if hold is None else hold
    _check_thresholds(floor, hold)
    live = x > hold
    root = jnp.sqrt(jnp.where(live, x, 1.0))
    held = jnp.sqrt(jnp.maximum(lax.stop_gradient(x), floor))
    return jnp.where(live, root, held)


def guarded_power(base, exponent, *, floor=0.0, hold=None):
    """``maximum(base, floor) ** exponent`` with the derivative held below ``hold``.

    A fractional power has an infinite slope at a zero base and a negative
    power an infinite value. The exponent's own derivative is propagated where
    the base is live.
    """
    hold = floor if hold is None else hold
    _check_thresholds(floor, hold)
    live = base > hold
    power = jnp.where(live, base, 1.0) ** exponent
    held = jnp.maximum(lax.stop_gradient(base), floor) ** lax.stop_gradient(exponent)
    return jnp.where(live, power, held)


def guarded_log(x, *, floor, hold=None, base=None):
    """``log(maximum(x, floor))`` with the derivative held below ``hold``.

    ``base=10`` evaluates ``jnp.log10`` (the value a ``log10`` expression
    returns); the default is the natural logarithm.
    """
    hold = floor if hold is None else hold
    _check_thresholds(floor, hold)
    if base is None:
        log = jnp.log
    elif base == 10:
        log = jnp.log10
    else:
        raise ValueError(f"unsupported logarithm base {base}")
    live = x > hold
    logarithm = log(jnp.where(live, x, 1.0))
    held = log(jnp.maximum(lax.stop_gradient(x), floor))
    return jnp.where(live, logarithm, held)
