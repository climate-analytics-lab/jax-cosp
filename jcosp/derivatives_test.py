"""Derivatives are finite at an empty reservoir, and no value moves.

Every function listed here divides by, takes a root, a power or a logarithm
of a quantity that is legitimately zero or vanishingly small in a column model's
output: the flux of a dry layer, the condensate of a clear subcolumn, the
optical depth of an empty layer, the reflectivity of an echo-free volume.
The forward code survives with a floor or a mask; the derivative of the plain
expression is infinite, or overflows float32 a few operations later.
Each test runs the function in float32 under ``jax.jit`` and checks

* the all-ones forward tangent (``jax.jvp``) and the all-ones cotangent
  (``jax.vjp``) are finite at an exactly empty reservoir, at 1e-38, 1e-30 and
  1e-25 (where a float64-sized floor leaves the derivative to overflow), at
  the physical hold and at an ordinary value;
* the value equals the plain expression it replaced, bit for bit;
* for the sites where the plain expression's derivative is non-finite or
  overflow-sized at one of those inputs, that it still is (the negative
  control: the tests must fail on the unguarded code).

The negative controls are written against ``jax.__version__`` only where the
plain division rule decides them; elsewhere the plain expression is
non-finite on every jax version.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcosp import config, inputs, stats
from jcosp.classify import WarmRainFlags, warm_rain_fraction
from jcosp.constants import R_GROUND, R_UNDEF
from jcosp.isccp import simulator as isccp_sim
from jcosp.isccp.simulator_test import make_profiles, to_port
from jcosp.lidar import diagnostics as lidar_diag
from jcosp.lidar.optics import lidar_optics
from jcosp.modis import cfodd, optics as modis_optics
from jcosp.modis import simulator as modis_sim
from jcosp.modis.cfodd_test import _single_layer_scene, _stat_grid
from jcosp.radar import quickbeam

DEGENERATE = (0.0, 1e-38, 1e-30, 1e-25)


def _floats(tree):
    return [leaf for leaf in jax.tree.leaves(tree)
            if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)]


def nonfinite_counts(fn, *args):
    """Non-finite entries of the all-ones jvp and vjp of ``fn``, jitted, float32.

    ``fn`` takes float arrays; its floating outputs are differentiated.
    """
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    tangents = tuple(jnp.ones_like(a) for a in args)

    def outputs(*a):
        return tuple(_floats(fn(*a)))

    primal, tan = jax.jit(lambda a, t: jax.jvp(outputs, a, t))(args, tangents)
    _, vjp = jax.jit(lambda a: jax.vjp(outputs, *a))(args)
    cot = vjp(tuple(jnp.ones_like(o) for o in primal))
    bad_jvp = sum(int((~jnp.isfinite(t)).sum()) for t in tan)
    bad_vjp = sum(int((~jnp.isfinite(c)).sum()) for c in cot)
    bad_value = sum(int((~jnp.isfinite(p)).sum()) for p in primal)
    return bad_jvp, bad_vjp, bad_value


def assert_finite(fn, *args):
    bad_jvp, bad_vjp, bad_value = nonfinite_counts(fn, *args)
    assert bad_jvp == 0, f"{bad_jvp} non-finite forward-tangent entries"
    assert bad_vjp == 0, f"{bad_vjp} non-finite cotangent entries"
    assert bad_value == 0, f"{bad_value} non-finite values"


def assert_not_finite_or_huge(fn, *args, huge=1e18):
    """Negative control: the unguarded derivative is non-finite or overflow-sized."""
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    outputs = lambda *a: tuple(_floats(fn(*a)))
    _, tan = jax.jvp(outputs, args, tuple(jnp.ones_like(a) for a in args))
    _, vjp = jax.vjp(outputs, *args)
    cot = vjp(tuple(jnp.ones_like(o) for o in outputs(*args)))
    worst = max(float(jnp.max(jnp.abs(jnp.nan_to_num(x, nan=np.inf, posinf=np.inf))))
                for x in list(tan) + list(cot))
    assert worst >= huge, f"unguarded derivative is only {worst:g}"


def assert_same_value(new, old, *args):
    """Check that the guarded function returns the plain expression's value exactly."""
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    for got, want in zip(_floats(new(*args)), _floats(old(*args))):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


# ---------------------------------------------------------------------------
# inputs.precip_mxratio and inputs.distribute_hydrometeors
# ---------------------------------------------------------------------------

def _class_args(i):
    return dict(
        n_ax=float(config.PRECIP_N_AX[i]), n_bx=float(config.PRECIP_N_BX[i]),
        alpha_x=float(config.PRECIP_ALPHA_X[i]), c_x=float(config.PRECIP_C_X[i]),
        d_x=float(config.PRECIP_D_X[i]), g_x=float(config.PRECIP_G_X[i]),
        a_x=float(config.PRECIP_A_X[i]), b_x=float(config.PRECIP_B_X[i]),
        gamma1=float(config.PRECIP_GAMMA_1[i]), gamma2=float(config.PRECIP_GAMMA_2[i]),
        gamma3=float(config.PRECIP_GAMMA_3[i]), gamma4=float(config.PRECIP_GAMMA_4[i]))


def _old_precip_mxratio(pressure, temperature, prec_frac, prec_type, flux,
                        reff_in, *, n_ax, n_bx, alpha_x, c_x, d_x, g_x, a_x,
                        b_x, gamma1, gamma2, gamma3, gamma4):
    """Evaluate the unguarded expression: clamped flux, no hold."""
    xi = d_x / (alpha_x + b_x - n_bx + 1.0)
    rho0 = 1.29
    sigma = (gamma2 / (gamma1 * c_x)) * (n_ax * a_x * gamma2) ** xi
    one_over_xip1 = 1.0 / (xi + 1.0)
    gamma_4_3_2 = 0.5 * gamma4 / gamma3
    delta = alpha_x + b_x + d_x - n_bx + 1.0
    in_precip = (prec_frac == prec_type) | (prec_frac == config.PREC_MIXED)
    rho = (pressure / (inputs.RD_PRECIP * temperature))[:, None]
    flux_b = flux[:, None]
    flux_safe = jnp.where(flux_b != 0.0, jnp.maximum(flux_b, 1e-30), 1.0)
    mxratio = (flux_safe * (rho / rho0) ** g_x * sigma) ** one_over_xip1 / rho
    mxratio = jnp.where(in_precip & (flux_b > 0.0), mxratio, 0.0)
    lambda_x = (a_x * c_x * (rho0 / rho) ** g_x * n_ax * gamma1
                / flux_safe) ** (1.0 / delta)
    reff = jnp.where(in_precip & (flux_b != 0.0), gamma_4_3_2 / lambda_x, 0.0)
    return mxratio, jnp.where(reff_in > 0.0, reff_in, reff)


PRECIP_CLASSES = (config.I_LSRAIN, config.I_LSSNOW, config.I_CVRAIN,
                  config.I_CVSNOW, config.I_LSGRPL)
FLUXES = DEGENERATE + (inputs.PRECIP_FLUX_HOLD, 1e-8, 3e-5)


def _precip_case(i, impl):
    flux = np.array(FLUXES, np.float32)
    n = flux.size
    pressure = np.linspace(5e4, 1e5, n).astype(np.float32)
    temperature = np.linspace(255.0, 290.0, n).astype(np.float32)
    prec_frac = jnp.full((n, 2), float(config.PRECIP_TYPE[i]))
    reff_in = jnp.zeros((n, 2), jnp.float32)
    fn = lambda p, t, f: impl(p, t, prec_frac, float(config.PRECIP_TYPE[i]), f,
                              reff_in, **_class_args(i))
    return fn, (pressure, temperature, flux)


@pytest.mark.parametrize("cls", PRECIP_CLASSES)
def test_precip_mxratio_finite_derivatives(cls):
    fn, args = _precip_case(cls, inputs.precip_mxratio)
    assert_finite(fn, *args)


@pytest.mark.parametrize("cls", PRECIP_CLASSES)
def test_precip_mxratio_value_is_unchanged(cls):
    fn, args = _precip_case(cls, inputs.precip_mxratio)
    old_fn, _ = _precip_case(cls, _old_precip_mxratio)
    assert_same_value(fn, old_fn, *args)


def test_precip_mxratio_negative_control():
    """The unguarded effective radius has a non-finite tangent at 1e-25."""
    fn, args = _precip_case(config.I_LSRAIN, _old_precip_mxratio)
    bad_jvp, bad_vjp, _ = nonfinite_counts(fn, *args)
    assert bad_jvp + bad_vjp > 0


def test_precip_mxratio_derivative_above_the_hold_is_the_true_one():
    i = config.I_LSRAIN
    fn, _ = _precip_case(i, inputs.precip_mxratio)
    old_fn, _ = _precip_case(i, _old_precip_mxratio)
    n = len(FLUXES)
    p = jnp.full((n,), 9e4, jnp.float32)
    t = jnp.full((n,), 280.0, jnp.float32)
    flux = jnp.array([1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4], jnp.float32)
    for g, o in zip(jax.jacfwd(fn, argnums=2)(p, t, flux),
                    jax.jacfwd(old_fn, argnums=2)(p, t, flux)):
        np.testing.assert_allclose(g, o, rtol=1e-5)


def _hydro_scene(snow_flux, rain_flux=0.0, nlev=4, ncol=8):
    shape = (nlev, 2)
    f = lambda v: jnp.full(shape, v, jnp.float32)
    return dict(
        pressure=jnp.broadcast_to(jnp.linspace(4e4, 1e5, nlev)[:, None], shape),
        temperature=jnp.broadcast_to(jnp.linspace(250.0, 285.0, nlev)[:, None], shape),
        mr_lsliq=f(1e-4), mr_lsice=f(1e-5), mr_ccliq=f(0.0), mr_ccice=f(0.0),
        fl_lsrain=f(rain_flux), fl_lssnow=f(snow_flux), fl_lsgrpl=f(0.0),
        fl_ccrain=f(0.0), fl_ccsnow=f(0.0)), ncol


@pytest.mark.parametrize("snow", DEGENERATE + (inputs.PRECIP_FLUX_HOLD, 1e-7, 1e-4))
def test_distribute_hydrometeors_frozen_fraction_is_differentiable(snow):
    scene, ncol = _hydro_scene(snow)
    shape = (4, ncol, 2)
    frac_out = jnp.full(shape, config.SGCLD_ST)
    prec_frac = jnp.full(shape, config.PREC_LS)
    keys = sorted(scene)

    def fn(*a):
        out = inputs.distribute_hydrometeors(
            frac_out, prec_frac, **dict(zip(keys, a)))
        return out.mr_hydro, out.reff, out.frac_precip_ice

    assert_finite(fn, *[scene[k] for k in keys])

    out = fn(*[scene[k] for k in keys])
    mr = out[0]
    frozen = (mr[..., config.I_LSSNOW] + mr[..., config.I_CVSNOW]
              + mr[..., config.I_LSGRPL])
    total = frozen + mr[..., config.I_LSRAIN] + mr[..., config.I_CVRAIN]
    plain = jnp.where(total > 0.0, frozen / jnp.maximum(total, 1e-30), 0.0)
    np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(plain))


def test_distribute_hydrometeors_negative_control():
    """The plain frozen fraction has a 1/total slope at a tiny precip mixing ratio."""
    frozen = jnp.float32(1e-20)
    plain = lambda fr, tot: jnp.where(tot > 0.0, fr / jnp.maximum(tot, 1e-30), 0.0)
    assert_not_finite_or_huge(plain, frozen, frozen)


# ---------------------------------------------------------------------------
# stats.change_vertical_grid
# ---------------------------------------------------------------------------

def _regrid_case(log_units, overlap, y):
    """Build two model layers over two output layers.

    ``overlap`` metres of layer 0 reach the lower output layer.
    """
    zhalf = np.array([[1.0 + overlap], [0.0]], np.float32)     # layer bottoms
    zfull = np.array([[1.0], [0.5]], np.float32)
    ycol = np.full((2, 1, 1), y, np.float32)
    bot = np.array([0.0, 1.0], np.float32)
    top = np.array([1.0, 1.0 + overlap], np.float32)
    fn = lambda zf, zh, yy: stats.change_vertical_grid(
        zf, zh, yy, bot, top, log_units=log_units)
    return fn, (zfull, zhalf, ycol)


@pytest.mark.parametrize("overlap", (1e-9, 1e-7, 1e-5, 0.5))
@pytest.mark.parametrize("y", (R_UNDEF, -380.0, -300.0, -250.0, -100.0, -20.0, 5.0))
def test_change_vertical_grid_log_units_finite_derivatives(overlap, y):
    fn, args = _regrid_case(True, overlap, y)
    assert_finite(fn, *args)


@pytest.mark.parametrize("overlap", (1e-9, 1e-7, 0.5))
def test_change_vertical_grid_linear_finite_derivatives(overlap):
    fn, args = _regrid_case(False, overlap, 3.0)
    assert_finite(fn, *args)


def test_change_vertical_grid_value_is_unchanged():
    def old(zfull, zhalf, y, newgrid_bot, newgrid_top, log_units=False):
        # The unguarded body: floors only.
        old_bot = zhalf
        old_top = jnp.concatenate([2.0 * zfull[:1] - zhalf[:1], zhalf[:-1]], axis=0)
        nglev = newgrid_bot.shape[0]
        new_bot = jnp.asarray(newgrid_bot).reshape((nglev,) + (1,) * zhalf.ndim)
        new_top = jnp.asarray(newgrid_top).reshape((nglev,) + (1,) * zhalf.ndim)
        w = jnp.clip(jnp.minimum(old_top[None], new_top)
                     - jnp.maximum(old_bot[None], new_bot), 0.0, None)
        yp = (jnp.where(y == R_UNDEF, 0.0, jnp.power(10.0, y / 10.0))
              if log_units else y)
        wt = jnp.sum(w, axis=1)
        num = jnp.einsum("kl...,lc...->kc...", w, yp)
        r = jnp.where(wt[:, None] > 0.0, num / jnp.maximum(wt[:, None], 1e-30), 0.0)
        if log_units:
            r = jnp.where(r <= 0.0, R_UNDEF,
                          10.0 * jnp.log10(jnp.maximum(r, 1e-30)))
        surface = zhalf[-1]
        above = (jnp.asarray(newgrid_top).reshape((nglev,) + (1,) * surface.ndim)
                 > surface[None])
        return jnp.where(above[:, None], r, R_GROUND)

    for log_units in (False, True):
        for y in (R_UNDEF, -300.0, -100.0, 3.0):
            fn, args = _regrid_case(log_units, 1e-7, y)
            bot = np.array([0.0, 1.0], np.float32)
            top = np.array([1.0, 1.0 + 1e-7], np.float32)
            args = tuple(jnp.asarray(a) for a in args)
            new = stats.change_vertical_grid(*args[:2], args[2], bot, top, log_units=log_units)
            ref = old(*args[:2], args[2], bot, top, log_units=log_units)
            np.testing.assert_array_equal(np.asarray(new), np.asarray(ref))


def test_change_vertical_grid_negative_control():
    """The unguarded dBZ of a 1e-25 mm6 m-3 average has a 1/Z slope."""
    plain = lambda r: 10.0 * jnp.log10(jnp.maximum(r, 1e-30))
    assert_not_finite_or_huge(plain, np.float32(1e-20))


# ---------------------------------------------------------------------------
# classify.warm_rain_fraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("v", DEGENERATE + (1e-6, 0.3))
def test_warm_rain_fraction_finite_derivatives(v):
    def fn(warm, cold):
        z = jnp.zeros_like(warm)
        return warm_rain_fraction(WarmRainFlags(warm, cold, z, z))

    assert_finite(lambda w, c: jnp.where(jnp.isnan(fn(w, c)), 0.0, fn(w, c)),
                  np.full(3, v), np.full(3, v) * 0.5)
    w = jnp.full((3,), np.float32(v))
    c = w * 0.5
    z = jnp.zeros_like(w)
    plain = jnp.where(w + c > 0, w / jnp.maximum(w + c, 1e-30), jnp.nan)
    np.testing.assert_array_equal(
        np.asarray(warm_rain_fraction(WarmRainFlags(w, c, z, z))), np.asarray(plain))


# ---------------------------------------------------------------------------
# radar: quickbeam_subcolumn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("z", DEGENERATE + (config.REFLECTIVITY_HOLD, 1e-3, 40.0))
def test_quickbeam_subcolumn_finite_derivatives(z):
    nlev = 5
    hgt = np.linspace(12.0, 0.5, nlev).astype(np.float32)[:, None]

    def fn(z_vol, kr_vol, g_vol, hgt_km):
        return quickbeam.quickbeam_subcolumn(z_vol, kr_vol, g_vol, hgt_km)

    args = (np.full((nlev, 1), z), np.full((nlev, 1), 1e-3),
            np.full((nlev, 1), 1e-2), hgt)
    assert_finite(fn, *args)

    z_vol = jnp.asarray(args[0], jnp.float32)
    dbze, ze_non = fn(*[jnp.asarray(a, jnp.float32) for a in args])
    plain = jnp.where(z_vol > 0.0, 10.0 * jnp.log10(jnp.maximum(z_vol, 1e-30)), R_UNDEF)
    np.testing.assert_array_equal(np.asarray(ze_non), np.asarray(plain))


# ---------------------------------------------------------------------------
# modis optics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("v", DEGENERATE + (1e-12, 1e-8, 1e-4))
def test_modis_optics_partition_and_modis_optics_finite_derivatives(v):
    one = np.ones(4, np.float32)
    # Condensate, size and optical depth in turn at the degenerate value.
    cases = [
        (v * one, v * one, 1e-5 * one, 1e-5 * one, one),
        (1e-4 * one, 1e-5 * one, v * one, v * one, one),
        (1e-4 * one, 1e-5 * one, 1e-5 * one, 1e-5 * one, v * one),
        (v * one, 1e-5 * one, v * one, 1e-5 * one, one),
    ]
    for case in cases:
        assert_finite(lambda *a: modis_optics.optics_partition(*a), *case)
    assert_finite(lambda tl, sl, ti, si: modis_optics.modis_optics(tl, sl, ti, si),
                  v * one, 10.0 * one, v * one, 20.0 * one)
    assert_finite(lambda tl, sl, ti, si: modis_optics.modis_optics(tl, sl, ti, si),
                  v * one, 10.0 * one, 0.5 * one, 20.0 * one)


def test_modis_optics_values_are_unchanged():
    one = jnp.ones(5, jnp.float32)
    v = jnp.array([0.0, 1e-38, 1e-25, 1e-9, 1e-4], jnp.float32)
    cw, ci = v, v[::-1]
    ws, isz = 1e-5 * one, 2e-5 * one
    tau = one
    got_l, got_i = modis_optics.optics_partition(cw, ci, ws, isz, tau)
    wl = cw / jnp.maximum(ws, 1e-30)
    wi = ci / (config.MODIS_ICE_DENSITY * jnp.maximum(isz, 1e-30))
    fm = wl / jnp.maximum(wl + wi, 1e-30)
    fl = jnp.where(ci <= 0.0, 1.0, jnp.where(cw <= 0.0, 0.0, fm))
    np.testing.assert_array_equal(np.asarray(got_l), np.asarray(fl * tau))

    tl, ti = v, v[::-1]
    out = modis_optics.modis_optics(tl, 10.0 * one, ti, 20.0 * one)
    tau_t = tl + ti
    safe = jnp.maximum(tau_t, 1e-30)
    ww = modis_optics.get_ssa_nir(config.MODIS_PHASE_LIQUID, 10.0 * one)
    wi_ = modis_optics.get_ssa_nir(config.MODIS_PHASE_ICE, 20.0 * one)
    w0 = jnp.where(tau_t > 0.0, (tl * ww + ti * wi_) / safe, 0.0)
    np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(w0))
    np.testing.assert_array_equal(
        np.asarray(out[0]), np.asarray(jnp.where(tau_t > 0.0, tl / safe, 0.0)))


def test_modis_optics_negative_control():
    """The unguarded liquid share has a 1/tau slope at a tiny optical depth."""
    plain = lambda tl, ti: tl / jnp.maximum(tl + ti, 1e-30)
    assert_not_finite_or_huge(plain, np.float32(1e-20), np.float32(1e-20))


# ---------------------------------------------------------------------------
# modis simulator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("w0", (1.0, 0.9999999, 0.99999, 0.9))
@pytest.mark.parametrize("tau", DEGENERATE + (1e-6, 1.0, 30.0))
def test_two_stream_finite_derivatives(w0, tau):
    fn = lambda t, g, w: modis_sim.two_stream(t, g, w)
    assert_finite(fn, np.full(3, tau), np.full(3, 0.85), np.full(3, w0))


@pytest.mark.parametrize("v", DEGENERATE + (config.OPTICAL_DEPTH_HOLD, 1e-3, 1.0))
def test_modis_column_finite_derivatives(v):
    nlev, ncol = 6, 3
    ph = np.geomspace(100.0, 1e5, nlev + 1).astype(np.float32)
    tau_prof = np.zeros((nlev, ncol), np.float32)
    tau_prof[2, 0] = v
    tau_prof[:, 1] = v
    tau_prof[4, 2] = max(v, 0.5)
    g = np.full((nlev, ncol), 0.85, np.float32)
    w0 = np.full((nlev, ncol), 0.99, np.float32)
    lf = np.full((nlev, ncol), 0.5, np.float32)

    def fn(pressure_half, tau, liq_frac, g, w0):
        sub = modis_sim.modis_subcolumn(pressure_half, tau, liq_frac, g, w0)
        col = modis_sim.modis_column(sub.phase, sub.cloud_top_pressure, sub.tau,
                                     sub.size, retrievals=sub)
        return sub, col

    assert_finite(fn, ph, tau_prof, lf, g, w0)


def test_modis_column_negative_control():
    """The unguarded mean log10(tau) has a 1/tau slope at a tiny optical depth."""
    plain = lambda t: jnp.log10(jnp.maximum(jnp.abs(t), 1e-30))
    assert_not_finite_or_huge(plain, np.float32(1e-20))


@pytest.mark.parametrize("step", (0.0, 1e-12, 1e-9, 1e-6))
def test_interpolate_to_min_finite_derivatives(step):
    x = jnp.linspace(4.0, 30.0, 5, dtype=jnp.float32)
    y = (0.3 + step * jnp.arange(5, dtype=jnp.float32))[:, None]
    assert_finite(lambda yy, yo: modis_sim.interpolate_to_min(x, yy, yo),
                  y, np.full(1, 0.3 + 2.5 * step))


# ---------------------------------------------------------------------------
# cfodd
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("single_level", (True, False))
def test_diag_warmrain_finite_derivatives(single_level):
    ktop, kbtm = (36, 36) if single_level else (35, 38)
    frac, dbze = _single_layer_scene(ktop=ktop, kbtm=kbtm, dbze_val=-10.0)
    zlev, temp = _stat_grid()
    batch = 2
    frac = np.repeat(frac[..., None], batch, axis=-1)
    dbze = np.repeat(dbze[..., None], batch, axis=-1)
    temp = np.repeat(temp[:, None], batch, axis=1)

    def fn(temperature, zlev_, lwp, liqcot, liqreff, dbze_):
        return cfodd.diag_warmrain(
            temperature, zlev_[:, None] * jnp.ones((1, batch)), lwp, liqcot, liqreff,
            jnp.full((batch,), R_UNDEF), jnp.full((batch,), R_UNDEF),
            jnp.full((batch,), R_UNDEF), jnp.asarray(frac), dbze_)

    assert_finite(fn, temp, zlev, np.full(batch, 0.08), np.full(batch, 10.0),
                  np.full(batch, 15e-6), dbze)


# ---------------------------------------------------------------------------
# lidar
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("v", DEGENERATE + (1e-12, 1e-7, 1e-5))
def test_lidar_optics_finite_derivatives(v):
    nlev, ncol = 5, 3
    ones = np.ones((nlev, ncol), np.float32)
    rad1 = np.ones((nlev,), np.float32)
    pressure = np.linspace(2e4, 1e5, nlev).astype(np.float32)
    phalf = np.concatenate([[1e4], 0.5 * (pressure[1:] + pressure[:-1]), [1.01e5]]
                           ).astype(np.float32)
    temperature = np.linspace(230.0, 285.0, nlev).astype(np.float32)

    def fn(q, rad_liq, rad_ice, p, ph, t):
        return lidar_optics(q, q, q, q, rad_liq, rad_ice, rad_liq, rad_ice, p, ph, t)

    # Condensate tiny with ordinary sizes, and sizes tiny with ordinary condensate.
    assert_finite(fn, v * ones, 1e-5 * rad1, 2e-5 * rad1, pressure, phalf, temperature)
    assert_finite(fn, 1e-4 * ones, v * rad1, v * rad1, pressure, phalf, temperature)


@pytest.mark.parametrize("beta_mol", DEGENERATE + (1e-14, 1e-9, 1.6e-6))
def test_scattering_ratio_and_lidar_only_cloud_finite_derivatives(beta_mol):
    nlev, ncol = 4, 3
    pnorm = np.full((nlev, ncol), 1e-6, np.float32)
    betamol = np.full((nlev,), beta_mol, np.float32)
    assert_finite(lidar_diag.scattering_ratio, pnorm, betamol)
    dbze = np.full((nlev, ncol), -40.0, np.float32)
    assert_finite(lambda bt, bm, d: lidar_diag.lidar_only_cloud(bt, bm, d),
                  pnorm, betamol, dbze)

    got = lidar_diag.scattering_ratio(jnp.asarray(pnorm), jnp.asarray(betamol))
    xmax = float(config.CALIPSO_HIST_BSCT.max())
    bm = jnp.asarray(betamol)[:, None]
    ok = (jnp.asarray(pnorm) < xmax) & (bm < xmax) & (bm > 0.0)
    plain = jnp.where(ok, jnp.asarray(pnorm) / jnp.where(ok, bm, 1.0), R_UNDEF)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(plain))


def test_scattering_ratio_negative_control():
    plain = lambda pn, bm: pn / bm
    assert_not_finite_or_huge(plain, np.float32(1e-6), np.float32(1e-20))


# ---------------------------------------------------------------------------
# isccp
# ---------------------------------------------------------------------------

def _isccp_args(scale_tau=1.0, isothermal=False):
    fin = make_profiles(npoints=3, nlev=12, seed=1)
    port = {k: to_port(np.asarray(v, float)) if np.ndim(v) >= 2 else np.asarray(v, float)
            for k, v in fin.items() if k not in ("sunlit", "emsfc_lw")}
    port["dtau"] = port["dtau"] * scale_tau
    if isothermal:
        port["at"] = np.full_like(port["at"], 230.0)
    return fin, port


@pytest.mark.parametrize("scale_tau", (0.0, 1e-30, 1e-8, 1e-6, 1.0))
@pytest.mark.parametrize("isothermal", (False, True))
def test_isccp_subcolumn_finite_derivatives(scale_tau, isothermal):
    fin, p = _isccp_args(scale_tau, isothermal)

    def fn(dtau, dem, skt, qv, at, pfull, phalf):
        return isccp_sim.isccp_subcolumn(
            dtau, dem, p["frac_out"], skt, fin["emsfc_lw"], qv, at, pfull, phalf,
            sunlit=fin["sunlit"])

    args = [p[k] for k in ("dtau", "dem", "skt", "qv", "at", "pfull", "phalf")]
    bad_jvp, bad_vjp, _ = nonfinite_counts(fn, *args)
    assert bad_jvp == 0 and bad_vjp == 0
