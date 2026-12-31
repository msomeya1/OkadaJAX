"""Faults at and near the vertical, and the other places where sin or cos(dip) changes sign.

Since v0.3.0 the A/B/C (1985) and AI/AJ/AK (1992) terms are computed by one
formula without 1/cos(dip), valid for every dip, and a near-vertical dip is no
longer rounded to vertical.  These tests pin what that buys: continuity in the
dip, accurate derivatives of every order through the vertical, float32 that
works there, and the mirrored formula for sin(dip) < 0.

Every fault here lies below the surface: a source that reaches above it is
flagged by the wrapper (IRET = 2, all zero), which would make a comparison
vacuous.
"""
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import PARAM_NAMES, put

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# A 40 x 20 km fault, its top edge 3 km deep (topleft origin).  For sin(dip) < 0
# the fault rises from its top-left corner, so it is put 30 km deep instead.
FAULT = dict(x_fault=2.0, y_fault=-5.0, depth=3.0, length=40.0, width=20.0,
             strike=30.0, rake=60.0, slip=1.0)
DEEP = 30.0


def _params(dip, dtype=jnp.float64, deep=None):
    p = dict(FAULT, dip=dip)
    if np.sin(np.radians(dip)) < 0.0 if deep is None else deep:
        p["depth"] = DEEP
    cpu = jax.devices("cpu")[0]
    return {k: put(v, cpu, dtype) for k, v in p.items()}


def _coords(with_z, dtype=jnp.float64, n=6):
    # Off the singular set: no station on the fault's plane or edge lines.
    g = np.linspace(-47.0, 61.0, n) + 0.37
    X, Y = np.meshgrid(g, g + 0.21, indexing="ij")
    cpu = jax.devices("cpu")[0]
    c = {"x": put(X, cpu, dtype), "y": put(Y, cpu, dtype)}
    if with_z:
        c["z"] = put(np.full_like(X, -1.5), cpu, dtype)
    return c


def _field(okada, coords, params, strain=True):
    out, iret = okada.compute(coords, params, compute_strain=strain, return_iret=True)
    assert not bool(jnp.any(iret == 2)), "test fault reaches above the surface"
    return np.stack([np.asarray(u) for u in out])


def _functional(okada, coords, params):
    ux, uy, uz = okada.compute(coords, params, compute_strain=False)
    return jnp.sum(ux + 2.0 * uy + 3.0 * uz)


def _rel(a, b):
    """max |a - b| per component over max |b| per component, worst component."""
    a, b = (np.asarray(v).reshape(len(v), -1) for v in (a, b))
    return float(np.max(np.max(np.abs(a - b), axis=1) / np.maximum(np.max(np.abs(b), axis=1), 1e-300)))


WITH_Z = pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])


# ---------------------------------------------------------------------------
# b. continuity in the dip at the vertical
# ---------------------------------------------------------------------------
@WITH_Z
@pytest.mark.parametrize("vertical", [90.0, 270.0])
def test_continuous_through_the_vertical(okada, with_z, vertical):
    """89.9999999 and 90 degrees differ by O(|cos(dip)|) = 1.7e-9, as they should.

    The FORTRAN rounds |cos(dip)| < 1e-6 to vertical, so the result jumped by
    O(1e-6) there, and the inclined formulae lost all precision before it.  Off
    the singular set the difference (relative to the field, per component) is
    the first-order change: within a few times |cos(dip)| -- measured 6.6 to 16
    times on this fault -- and the same multiple of |cos(dip)| at 1e-7 degrees
    as at 1e-5 degrees, i.e. linear, without a jump.  Displacement and strain."""
    c = _coords(with_z)
    ref = _field(okada, c, _params(vertical))
    for sign in (-1.0, 1.0):
        ratio = {}
        for delta in (1e-7, 1e-5):
            dip = vertical + sign * delta
            cos_dip = abs(np.cos(np.radians(dip)))
            ratio[delta] = _rel(_field(okada, c, _params(dip)), ref) / cos_dip
            assert ratio[delta] < 30.0, \
                f"dip={dip}: differs from dip={vertical} by {ratio[delta]:.1f} x |cos(dip)|"
        assert abs(ratio[1e-7] - ratio[1e-5]) < 1e-2 * ratio[1e-5], \
            f"not linear in the dip next to {vertical}: {ratio}"


# ---------------------------------------------------------------------------
# d. derivative in the dip through 90, 0, 180 and 270 degrees
# ---------------------------------------------------------------------------
def _dip_grad(okada, coords, dip, deep=None):
    p = _params(dip, deep=deep)
    return float(jax.grad(lambda d: _functional(okada, coords, dict(p, dip=d)))(p["dip"]))


@WITH_Z
@pytest.mark.parametrize("at", [0.0, 90.0, 180.0, 270.0])
def test_value_and_dip_derivative_continuous_where_sin_or_cos_changes_sign(okada, with_z, at):
    """sin(dip) changes sign at 0 and 180 (the mirrored formula takes over),
    cos(dip) at 90 and 270.  Value and d/d(dip) on either side agree to the
    first-order change, and d/d(dip) matches a central difference across."""
    c = _coords(with_z)
    h = 1e-6
    deep = at in (0.0, 180.0)           # one depth on both sides
    f = {s: float(_functional(okada, c, _params(at + s * h, deep=deep))) for s in (-1, 0, 1)}
    g = {s: _dip_grad(okada, c, at + s * h, deep) for s in (-1, 0, 1)}
    scale = max(abs(g[0]), 1e-12)
    # Value: the jump across must be the derivative times the step.
    assert abs((f[1] - f[-1]) / (2 * h) - g[0]) < 1e-5 * scale, \
        f"dip={at}: central difference {(f[1] - f[-1]) / (2 * h)!r} vs AD {g[0]!r}"
    for s in (-1, 1):
        assert abs(g[s] - g[0]) < 1e-4 * scale, \
            f"d/d(dip) at {at + s * h}: {g[s]!r} but {g[0]!r} at {at}"


@WITH_Z
@pytest.mark.parametrize("dip", [200.0, 269.99, 270.0, 300.0])
def test_gradients_with_negative_sin_dip_match_finite_differences(okada, with_z, dip):
    """sin(dip) < 0: the formula is evaluated at the mirror (ET, SD) -> (-ET, -SD).
    Every parameter derivative, d/d(dip) included."""
    c = _coords(with_z)
    p = _params(dip)
    grad = jax.grad(lambda q: _functional(okada, c, q))(p)
    for name in PARAM_NAMES:
        v0 = float(p[name])
        h = 1e-5 * max(abs(v0), 1.0)
        fd = (float(_functional(okada, c, dict(p, **{name: put(v0 + h, jax.devices("cpu")[0])})))
              - float(_functional(okada, c, dict(p, **{name: put(v0 - h, jax.devices("cpu")[0])})))) / (2 * h)
        ad = float(grad[name])
        err = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
        assert err < 1e-6, f"dip={dip}, d/d({name}): AD={ad!r} vs FD={fd!r} (rel. err {err:.3e})"


# ---------------------------------------------------------------------------
# d. second derivatives near the vertical
# ---------------------------------------------------------------------------
HESS_NAMES = ("dip", "depth", "strike", "width")


@pytest.mark.parametrize("dip", [89.9999999, 90.0, 90.001])
def test_hessian_near_the_vertical_is_finite_and_matches_the_gradient(okada, dip):
    """The 1/cos(dip) cancellation hit each derivative harder; the Hessian at
    the vertical used to be wrong (the surrogate gradient has no second
    derivative of its own).  Now it is finite and matches a central difference
    of the gradient."""
    c = _coords(False, n=5)
    p = _params(dip)
    cpu = jax.devices("cpu")[0]
    base = {k: v for k, v in p.items() if k not in HESS_NAMES}

    def f(vec):
        return _functional(okada, c, dict(base, **{k: vec[i] for i, k in enumerate(HESS_NAMES)}))

    v0 = jnp.stack([p[k] for k in HESS_NAMES])
    H = np.asarray(jax.hessian(f)(v0))
    assert np.all(np.isfinite(H))
    grad = jax.grad(f)
    for j in range(len(HESS_NAMES)):
        h = 1e-4 * max(abs(float(v0[j])), 1.0)
        e = jnp.zeros_like(v0).at[j].set(h)
        col = (np.asarray(grad(v0 + e)) - np.asarray(grad(v0 - e))) / (2 * h)
        err = np.max(np.abs(H[:, j] - col)) / np.max(np.abs(H))
        assert err < 1e-5, f"dip={dip}: Hessian column {HESS_NAMES[j]} off by {err:.3e}"
    assert np.max(np.abs(H - H.T)) <= 1e-10 * np.max(np.abs(H))


# ---------------------------------------------------------------------------
# d. jit and eager agree at and near the vertical
# ---------------------------------------------------------------------------
@WITH_Z
def test_jit_and_eager_agree_near_the_vertical(okada, with_z):
    """Under jit XLA fuses and may round differently, and evaluates the masks
    of the series/direct switches separately; the result must still agree with
    the eager one to rounding (values and gradient).  One compilation serves
    every dip (the dip is an argument)."""
    c = _coords(with_z, n=5)
    vg = jax.value_and_grad(lambda q: _functional(okada, c, q))
    vg_jit = jax.jit(vg)
    for dip in (89.9999999, 90.0, 269.9999999):
        p = _params(dip, deep=True)          # one depth: no retrace
        (v1, g1), (v2, g2) = vg(p), vg_jit(p)
        assert abs(float(v1) - float(v2)) <= 1e-13 * abs(float(v1))
        gmax = max(abs(float(g1[k])) for k in PARAM_NAMES)
        for k in PARAM_NAMES:
            assert abs(float(g1[k]) - float(g2[k])) <= 1e-12 * gmax, \
                f"dip={dip}, d/d({k}): eager {float(g1[k])!r} vs jit {float(g2[k])!r}"


# ---------------------------------------------------------------------------
# d. float32 at and near the vertical
# ---------------------------------------------------------------------------
F32_DIPS = [89.9, 89.99, 89.9999, 89.9999999, 90.0, 90.001, 269.9999999]

_F32_SCRIPT = r"""
import json, sys, warnings
import numpy as np
import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp
sys.path.insert(0, {tests!r})
import OkadaJAX
from test_near_vertical import _params, _coords, _field, _functional
jax.config.update("jax_enable_x64", False)   # conftest, imported above, turns it on
warnings.simplefilter("ignore")
okada = OkadaJAX.OkadaWrapper()
out = {{"file": OkadaJAX.__file__}}
for with_z in (False, True):
    c = _coords(with_z, jnp.float32)
    for dip in {dips!r}:
        p = _params(dip, jnp.float32)
        grad = jax.grad(lambda q: _functional(okada, c, q))(p)
        out[f"{{with_z}}-{{dip}}"] = dict(
            dtype=str(c["x"].dtype),
            field=_field(okada, c, p).astype(float).tolist(),
            grad=[float(grad[k]) for k in {names!r}])
json.dump(out, sys.stdout)
"""


@pytest.fixture(scope="module")
def float32_results():
    """float32 needs x64 off, which is process-wide: run in a subprocess."""
    env = dict(os.environ, JAX_ENABLE_X64="0",
               PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    script = _F32_SCRIPT.format(tests=HERE, dips=F32_DIPS, names=PARAM_NAMES)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env=env, cwd=HERE, timeout=1800)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout)
    assert os.path.dirname(os.path.dirname(out.pop("file"))) == ROOT, "subprocess imported another OkadaJAX"
    return out


@WITH_Z
@pytest.mark.parametrize("dip", F32_DIPS)
def test_float32_near_the_vertical_agrees_with_float64(okada, float32_results, with_z, dip):
    """Up to v0.2.2 float32 broke down near the vertical: 2e-2 at 89.9 degrees,
    2 at 89.99 on a 100 x 50 km fault.  The formulae without 1/cos(dip) leave
    only the ordinary float32 rounding, measured about 1e-6."""
    r = float32_results[f"{with_z}-{dip}"]
    assert r["dtype"] == "float32"
    c = _coords(with_z)
    p = _params(dip)
    ref = _field(okada, c, p)
    err = _rel(np.array(r["field"]), ref)
    assert err < 1e-5, f"dip={dip}: float32 field off by {err:.3e}"
    grad = jax.grad(lambda q: _functional(okada, c, q))(p)
    g64 = np.array([float(grad[k]) for k in PARAM_NAMES])
    gerr = np.max(np.abs(np.array(r["grad"]) - g64)) / np.max(np.abs(g64))
    # The gradient of the summed functional is looser: measured up to 2.2e-5
    # at 269.9999999 degrees (d/d(slip) of the 30 km deep fault), and as much
    # (2.4e-5 to 5.0e-5) at 269 degrees, |cos(dip)| = 0.017 -- ordinary float32
    # cancellation in the sum, not a near-vertical effect.
    assert gerr < 1e-4, f"dip={dip}: float32 gradient off by {gerr:.3e}"
