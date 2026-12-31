"""Near a vertical fault, against Okada's original formulae at 100 digits.

The A/B/C (1985) and AI/AJ/AK (1992) terms are computed in a form that does not
divide by cos(dip) (`OkadaJAX.utils._regular_terms`).  The reference is the
original inclined-fault forms, evaluated with mpmath where their 1/cos(dip)
cancellations cost nothing; see ``tests/golden/generate_near_vertical_reference.py``
for the cases and the keys of the file (the same file as in OkadaTorch).
mpmath is not needed here.

SRECTF is compared as a whole: its per-corner terms are not Okada's (A1 and A5
differ by a term that does not depend on ET), only the sum is.  For DC3D the
six terms of `_UB` that changed are compared one by one, since there is no
mpmath DC3D: directly per corner where they are the same functions, and as the
difference of the two ET corners where they differ by an ET-independent term
(AI4 always; all six for sin(dip) < 0).

The derivative with respect to the dip is taken in forward mode, along
(d SD, d CD) = (CD, -SD).  float32 needs x64 off, which is process-wide, so the
float32 cases run in a subprocess, as in ``test_near_vertical.py``.  Everything
runs on the CPU.
"""
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OkadaJAX import SRECTF
from OkadaJAX.utils import _ub_dip_terms, fault_geometry

from conftest import GOLDEN_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PATH = os.path.join(GOLDEN_DIR, "near_vertical_reference.npz")
TERMS = ["AI3", "AI4", "AK1", "AK3", "AJ3", "AJ6"]
# Measured: SRECTF 2.7e-13 (value) and 3.6e-12 (d/d(dip)); terms 7.3e-15 and 1.3e-13
# (OkadaTorch: the same, d/d(dip) of SRECTF 3.1e-12).
TOL64 = {"value": 1e-12, "ddip": 1e-11}
TOL64_TERMS = {"value": 1e-13, "ddip": 1e-12}
# float32, measured: terms 3.8e-6 (value) and 1.7e-5 (d/d(dip)).  SRECTF as a whole is
# up to 2.4e-4 (7.2e-4), as ill-conditioned as the same cases at cos(dip) = 0;
# see test_srectf_float32_is_as_good_as_on_a_vertical_fault.
TOL32_TERMS = {"value": 1e-5, "ddip": 1e-4}


@pytest.fixture(scope="module")
def ref():
    if not os.path.exists(PATH):
        pytest.skip("run tests/golden/generate_near_vertical_reference.py first")
    return np.load(PATH)


def _on_cpu(a, dtype):
    # Cast in NumPy first: with x64 off, device_put of a float64 array would
    # truncate it with a warning rather than on request.
    return jax.device_put(np.asarray(a).astype(np.dtype(dtype)), jax.devices("cpu")[0])


def _with_dip_derivative(f, SD, CD, dtype):
    """f(SD, CD) -> list of arrays; returns (values, d/d(dip)) stacked on axis 1."""
    value, ddip = jax.jvp(lambda s, c: jnp.stack(f(s, c), 1), (SD, CD), (CD, -SD))
    assert value.dtype == jnp.dtype(dtype), f"computed in {value.dtype}, not {dtype}"
    return np.asarray(value, dtype=np.float64), np.asarray(ddip, dtype=np.float64)


def _srectf(args, dtype):
    a = _on_cpu(args, dtype)
    rest = [a[:, i] for i in (0, 1, 2, 3, 4, 5)]
    disl = [a[:, i] for i in (8, 9, 10)]
    return _with_dip_derivative(
        lambda SD, CD: SRECTF(*rest, SD, CD, *disl, compute_strain=True),
        a[:, 6], a[:, 7], dtype)


def _vertical(args):
    """The same cases with cos(dip) = 0 exactly."""
    v = args.copy()
    v[:, 6], v[:, 7] = np.sign(args[:, 6]), 0.0
    return v


def _terms(args, dtype):
    a = _on_cpu(args, dtype)
    XI, Q, SD, CD = a[:, 0], a[:, 3], a[:, 4], a[:, 5]
    values, derivatives = [], []
    for ET in (a[:, 1], a[:, 2]):
        def f(SD, CD, ET=ET):
            zero = jnp.zeros_like(XI)
            C2 = fault_geometry(XI, ET, Q, SD, CD, zero, zero)
            RD = C2.R + C2.D
            return list(_ub_dip_terms(XI, ET, Q, C2.R, RD, C2.RET, C2.XI2, C2.Q2,
                                      SD, CD, 1.0 / (C2.R * RD)))
        v, d = _with_dip_derivative(f, SD, CD, dtype)
        values.append(v)
        derivatives.append(d)
    return np.stack(values, 1), np.stack(derivatives, 1)


def _group_err(got, ref):
    """Per case, |got - ref| relative to the largest |ref| of its group
    (displacements U1..U3, derivatives U11..U32)."""
    out = np.empty_like(ref)
    for g in (slice(0, 3), slice(3, 9)):
        out[:, g] = np.abs(got[:, g] - ref[:, g]) / np.abs(ref[:, g]).max(1, keepdims=True)
    return out.max(1)


_F32_SCRIPT = r"""
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp
sys.path.insert(0, {tests!r})
import OkadaJAX
import test_near_vertical_reference as t
jax.config.update("jax_enable_x64", False)   # conftest, imported above, turns it on
ref = np.load(t.PATH)
out = dict(imported=np.array(OkadaJAX.__file__))
out["srectf_value"], out["srectf_ddip"] = t._srectf(ref["srectf_args"], jnp.float32)
out["vertical_value"], out["vertical_ddip"] = t._srectf(t._vertical(ref["srectf_args"]), jnp.float32)
out["terms_value"], out["terms_ddip"] = t._terms(ref["terms_args"], jnp.float32)
np.savez({out!r}, **out)
"""


@pytest.fixture(scope="module")
def float32_results(ref, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("near_vertical_f32") / "f32.npz")
    env = dict(os.environ, JAX_ENABLE_X64="0", JAX_PLATFORMS="cpu",
               PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    run = subprocess.run([sys.executable, "-c", _F32_SCRIPT.format(tests=HERE, out=path)],
                         capture_output=True, text=True, env=env, cwd=HERE, timeout=1800)
    assert run.returncode == 0, run.stderr[-3000:]
    out = dict(np.load(path))
    assert os.path.dirname(os.path.dirname(str(out.pop("imported")))) == ROOT, \
        "subprocess imported another OkadaJAX"
    return out


def test_cases_cover_both_sides_of_vertical(ref):
    a = ref["srectf_args"]
    cd, sd = a[:, 7], a[:, 6]
    assert np.abs(cd).min() < 1e-16 and np.abs(cd).max() >= 0.1
    for c in (1e-12, 1e-6, 1e-1):
        for c_sign in (1, -1):
            for s_sign in (1, -1):
                assert np.any((cd == c_sign * c) & (np.sign(sd) == s_sign))


def test_srectf_float64(ref):
    value, ddip = _srectf(ref["srectf_args"], jnp.float64)
    for what, got, want in (("value", value, ref["srectf_out"]),
                            ("ddip", ddip, ref["srectf_ddip"])):
        err = _group_err(got, want)
        i = err.argmax()
        assert err[i] < TOL64[what], (
            f"SRECTF {what}: rel. err {err[i]:.2e} at case {i}, args {ref['srectf_args'][i]}")


def test_srectf_float32_is_as_good_as_on_a_vertical_fault(ref, float32_results):
    """float32 near vertical: as accurate as the same cases with cos(dip) = 0.

    Some cases are ill-conditioned in float32 whatever the dip (the four corners
    cancel), so the error is measured against that: float32 against float64 at
    cos(dip) = 0, the same code.
    """
    v64, d64 = _srectf(_vertical(ref["srectf_args"]), jnp.float64)
    r = float32_results
    for what, got, want, floor in (
            ("value", r["srectf_value"], ref["srectf_out"], _group_err(r["vertical_value"], v64)),
            ("ddip", r["srectf_ddip"], ref["srectf_ddip"], _group_err(r["vertical_ddip"], d64))):
        err = _group_err(got, want)
        excess = err - (1e-5 + 10.0 * floor)
        i = excess.argmax()
        assert excess[i] <= 0.0, (
            f"SRECTF float32 {what}: rel. err {err[i]:.2e} at case {i} "
            f"(cos(dip) = 0: {floor[i]:.2e}), args {ref['srectf_args'][i]}")


def _check_terms(args, value, ddip, ref, tol):
    upward = args[:, 4] > 0.0
    for what, got, want, want_dET in (
            ("value", value, ref["terms_out"], ref["terms_dET"]),
            ("ddip", ddip, ref["terms_ddip"], ref["terms_ddip_dET"])):
        # Scales: AI3 and AI4 are dimensionless, the others 1/length.
        scale_ai = np.maximum(np.abs(want[:, :, 0]).max(1), np.abs(want_dET[:, 1]))
        scale_ajk = np.abs(want_dET[:, 2:]).max(1)
        got_dET = got[:, 0] - got[:, 1]
        for j, name in enumerate(TERMS):
            scale = scale_ai if j < 2 else scale_ajk
            err = np.abs(got_dET[:, j] - want_dET[:, j]) / scale
            assert err.max() < tol[what], f"{name} {what}, ET difference: {err.max():.2e}"
            if name == "AI4":
                continue        # differs from Okada's per corner
            w = want[upward][:, :, j]
            err = np.abs(got[upward][:, :, j] - w) / np.abs(w).max(1, keepdims=True)
            assert err.max() < tol[what], f"{name} {what}, per corner: {err.max():.2e}"


def test_ub_terms_float64(ref):
    args = ref["terms_args"]
    _check_terms(args, *_terms(args, jnp.float64), ref, TOL64_TERMS)


def test_ub_terms_float32(ref, float32_results):
    r = float32_results
    _check_terms(ref["terms_args"], r["terms_value"], r["terms_ddip"], ref, TOL32_TERMS)
