"""The public contract of OkadaWrapper: shapes, dtypes, devices, validation.

Most of these are cheap guards that would have caught the C-*, D-* and J-3
issues in DEBUG_NOTES.md.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import finite, make_coords, make_params, put



# ---------------------------------------------------------------------------
# shapes and containers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(7,), (3, 4), (2, 3, 4)])
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_output_shape_follows_coordinate_shape(okada, device, shape, with_z):
    rng = np.random.default_rng(0)
    coords = {"x": put(rng.uniform(-50, 50, shape), device),
              "y": put(rng.uniform(-50, 50, shape), device)}
    if with_z:
        coords["z"] = put(-rng.uniform(1, 11, shape), device)
    for strain, n in ((False, 3), (True, 12)):
        out = okada.compute(coords, make_params(device), compute_strain=strain)
        assert len(out) == n and all(t.shape == shape for t in out)


def test_gradient_and_hessian_preserve_coordinate_shape(okada, device):
    coords, params = make_coords(device, with_z=True, n=4), make_params(device)
    for g in okada.gradient(coords, params, arg="x", compute_strain=False):
        assert g.shape == coords["x"].shape
    for h in okada.hessian(coords, params, arg1="x", arg2="y", compute_strain=False):
        assert h.shape == coords["x"].shape


@pytest.mark.parametrize("where,key", [("coords", "Z"), ("coords", "unused"),
                                       ("params", "widht"), ("params", "openning"),
                                       ("params", "dpeth")])
def test_unknown_keys_raise(okada, device, where, key):
    """'Z' silently selected the surface formulation, 'widht' a point source."""
    coords, params = make_coords(device), make_params(device)
    (coords if where == "coords" else params)[key] = put(1.0, device)
    with pytest.raises(ValueError, match="unrecognized"):
        okada.compute(coords, params, compute_strain=False)


def test_inputs_are_not_mutated(okada, device):
    coords, params = make_coords(device), make_params(device)
    before_c, before_p = dict(coords), dict(params)
    okada.compute(coords, params, compute_strain=True)
    assert coords.keys() == before_c.keys() and params.keys() == before_p.keys()
    assert all(coords[k] is before_c[k] for k in coords)
    assert all(params[k] is before_p[k] for k in params)


# ---------------------------------------------------------------------------
# device / dtype
# ---------------------------------------------------------------------------
def test_output_stays_on_the_input_device(okada, device):
    out = okada.compute(make_coords(device, with_z=True), make_params(device),
                        compute_strain=True)
    assert all(t.devices() == {device} for t in out)


def test_uniform_dtype_is_preserved(okada, device):
    out = okada.compute(make_coords(device, with_z=True), make_params(device),
                        compute_strain=True)
    assert all(t.dtype == jnp.float64 for t in out)


def test_float32_works_but_warns(okada, device):
    """float32 is JAX's default unless jax_enable_x64 is set.  It is not
    rejected, but it costs accuracy and must not happen silently."""
    coords = make_coords(device, dtype=jnp.float32, with_z=True)
    params = make_params(device, dtype=jnp.float32)
    with pytest.warns(UserWarning, match="float32"):
        out = okada.compute(coords, params, compute_strain=True)
    assert all(t.dtype == jnp.float32 for t in out)


@pytest.mark.parametrize("coord_dtype,param_dtype",
                         [(jnp.float32, jnp.float64), (jnp.float64, jnp.float32)])
def test_mixed_dtypes_are_promoted(okada, device, coord_dtype, param_dtype):
    out = okada.compute(make_coords(device, dtype=coord_dtype, with_z=True),
                        make_params(device, dtype=param_dtype), compute_strain=True)
    assert all(t.dtype == jnp.float64 for t in out)


def test_promotion_gives_the_float64_answer(okada, device):
    coords = make_coords(device, with_z=True)
    p32 = make_params(device, dtype=jnp.float32)
    mixed = okada.compute(coords, p32, compute_strain=True)
    ref = okada.compute(coords, {k: v.astype(jnp.float64) for k, v in p32.items()},
                        compute_strain=True)
    assert all(bool(jnp.array_equal(a, b)) for a, b in zip(mixed, ref))


def test_promotion_keeps_the_gradient(okada, device):
    coords, params = make_coords(device), make_params(device, dtype=jnp.float32)
    g = jax.grad(lambda s: jnp.sum(okada.compute(coords, dict(params, slip=s),
                                                 compute_strain=False)[0]))(params["slip"])
    assert g.dtype == jnp.float32 and bool(jnp.isfinite(g)) and float(g) != 0.0


def test_mixed_devices_are_rejected(okada):
    """D-3 needs no code: JAX refuses arrays committed to different devices."""
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        pytest.skip("needs a GPU")
    gpu = gpus[1] if len(gpus) > 1 else gpus[0]
    with pytest.raises(ValueError, match="device"):
        okada.compute(make_coords(gpu), make_params(jax.devices("cpu")[0]),
                      compute_strain=False)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_missing_required_keys_raise(okada, device):
    """ValueError rather than AssertionError: `python -O` strips assertions."""
    coords, params = make_coords(device), make_params(device)
    with pytest.raises(ValueError, match="missing"):
        okada.compute({"x": coords["x"]}, params, compute_strain=False)
    with pytest.raises(ValueError, match="missing"):
        okada.compute(coords, {k: v for k, v in params.items() if k != "dip"},
                      compute_strain=False)


@pytest.mark.parametrize("method", ["compute", "gradient", "hessian"])
def test_all_three_methods_validate_identically(okada, device, method):
    params = {k: v for k, v in make_params(device).items() if k != "slip"}
    kw = {"gradient": dict(arg="depth"), "hessian": dict(arg1="depth", arg2="dip")}
    with pytest.raises(ValueError, match="missing"):
        getattr(okada, method)(make_coords(device), params, compute_strain=False,
                               **kw.get(method, {}))


def test_mismatched_coordinate_shapes_raise(okada, device):
    coords = make_coords(device)
    coords["y"] = coords["y"][:-1]
    with pytest.raises(ValueError, match="same shape"):
        okada.compute(coords, make_params(device), compute_strain=False)


def test_invalid_gradient_arg_raises(okada, device):
    with pytest.raises(ValueError):
        okada.gradient(make_coords(device), make_params(device),
                       arg="not_a_parameter", compute_strain=False)


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("origin", ["TopLeft", "centre", "", "top-left"])
def test_invalid_fault_origin_raises_valueerror(okada, device, with_z, origin):
    """The DC3D branch raised ValueError but the SRECTF branch fell through to
    `return out` with `out` unbound."""
    with pytest.raises(ValueError, match="fault_origin"):
        okada.compute(make_coords(device, with_z=with_z), make_params(device),
                      compute_strain=False, fault_origin=origin)


def test_invalid_fault_origin_is_caught_even_for_a_point_source(okada, device):
    with pytest.raises(ValueError, match="fault_origin"):
        okada.compute(make_coords(device), make_params(device, rect=False),
                      compute_strain=False, fault_origin="TopLeft")


@pytest.mark.parametrize("drop", ["length", "width"])
def test_partial_rectangle_parameters_raise(okada, device, drop):
    params = {k: v for k, v in make_params(device).items() if k != drop}
    with pytest.raises(ValueError, match="rectangular fault"):
        okada.compute(make_coords(device), params, compute_strain=False)


def test_a_point_source_still_needs_neither_length_nor_width(okada, device):
    out = okada.compute(make_coords(device), make_params(device, rect=False),
                        compute_strain=False)
    assert len(out) == 3 and finite(out)


def test_hessian_reports_the_actual_problem(okada, device):
    coords, params = make_coords(device), make_params(device)   # no "z"
    with pytest.raises(ValueError, match="not a key"):
        okada.hessian(coords, params, arg1="x", arg2="z", compute_strain=False)
    with pytest.raises(ValueError, match="both be"):
        okada.hessian(coords, params, arg1="x", arg2="depth", compute_strain=False)


@pytest.mark.parametrize("nu", [0.5, -1.0, 1.5, 1.0, 100.0])
def test_invalid_poisson_ratio_raises(okada, device, nu):
    with pytest.raises(ValueError, match="Poisson"):
        okada.compute(make_coords(device), make_params(device), compute_strain=True, nu=nu)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.3, 0.49])
def test_valid_poisson_ratios_are_accepted(okada, device, nu):
    assert finite(okada.compute(make_coords(device), make_params(device),
                                compute_strain=True, nu=nu))


def test_positive_z_is_flagged_rather_than_rejected(okada, device):
    """z > 0 is reported through IRET, not by raising: raising needs a
    data-dependent Python branch, which cannot be traced by jax.jit."""
    coords = make_coords(device, with_z=True)
    coords["z"] = jnp.abs(coords["z"])
    out, iret = okada.compute(coords, make_params(device), compute_strain=False,
                              return_iret=True)
    assert bool(jnp.all(iret == 2)) and all(bool(jnp.all(t == 0.0)) for t in out)


# ---------------------------------------------------------------------------
# Python numbers (C-6 is already fine in JAX, except for coordinates)
# ---------------------------------------------------------------------------
def test_scalar_python_floats_are_accepted(okada, device):
    coords = make_coords(device)
    params = {k: float(v) for k, v in make_params(device).items()}
    out = okada.compute(coords, params, compute_strain=False)
    assert all(t.devices() == {device} and t.dtype == coords["x"].dtype for t in out)


def _device_params():
    cpu = jax.devices("cpu")[0]
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        return [pytest.param(cpu, id="cpu")]
    gpu = gpus[1] if len(gpus) > 1 else gpus[0]
    # With a GPU present, arithmetic on Python floats alone (the trig in
    # setup()) would run on JAX's *default* device unless they are put where
    # the coordinates are -- which is what the CPU case checks.
    return [pytest.param(cpu, id="cpu"), pytest.param(gpu, id="gpu")]


@pytest.mark.parametrize("device", _device_params())
def test_python_floats_give_the_same_answer_as_arrays(okada, device):
    """Bit-identical, which also means computed on the same device: a Python
    float has no device, so it must be put where the coordinates are."""
    coords, arrays = make_coords(device, with_z=True), make_params(device)
    a = okada.compute(coords, arrays, compute_strain=True)
    b = okada.compute(coords, {k: float(v) for k, v in arrays.items()}, compute_strain=True)
    assert all(bool(jnp.array_equal(u, v)) for u, v in zip(a, b))


@pytest.mark.parametrize("method", ["compute", "gradient", "hessian"])
def test_all_three_methods_accept_python_floats(okada, device, method):
    params = {k: float(v) for k, v in make_params(device).items()}
    kw = {"gradient": dict(arg="x"), "hessian": dict(arg1="x", arg2="y")}
    assert finite(getattr(okada, method)(make_coords(device), params, compute_strain=False,
                                         **kw.get(method, {})))


def test_scalar_coordinates_are_accepted(okada, device):
    out = okada.compute({"x": 12.0, "y": -34.0}, make_params(device), compute_strain=False)
    assert all(t.ndim == 0 for t in out)


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_integer_coordinates_do_not_truncate_float_parameters(okada, device, with_z):
    """Integer coordinates must not fix the working dtype for everyone, or
    `depth=6.5, dip=57.3` would be cast to 6 and 57 (OkadaTorch had this bug).
    Python floats, numpy scalars and 0-d numpy arrays are all cast, not promoted."""
    floats = {k: jnp.round(v) for k, v in make_coords(device, with_z=with_z).items()}
    ints = {k: v.astype(jnp.int32) for k, v in floats.items()}
    p = {k: float(v) for k, v in make_params(device, dip=57.3).items()}
    for params in (p, {**{k: np.float64(v) for k, v in p.items()},
                       "depth": np.array(p["depth"])}):
        got = okada.compute(ints, params, compute_strain=True)
        ref = okada.compute(floats, params, compute_strain=True)
        assert all(t.dtype == floats["x"].dtype for t in got)
        assert all(bool(jnp.array_equal(a, b)) for a, b in zip(got, ref))


# ---------------------------------------------------------------------------
# C-5: the tensile and isotropic source components
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("rect", [False, True], ids=["point", "rect"])
def test_opening_is_accepted_and_changes_the_field(okada, device, with_z, rect):
    coords, params = make_coords(device, with_z=with_z), make_params(device, rect=rect)
    base = okada.compute(coords, params, compute_strain=True)
    opened = okada.compute(coords, dict(params, opening=put(2.0, device)), compute_strain=True)
    assert finite(opened)
    assert not bool(jnp.allclose(jnp.stack(base), jnp.stack(opened)))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("rect", [False, True], ids=["point", "rect"])
def test_opening_defaults_to_zero(okada, device, with_z, rect):
    coords, params = make_coords(device, with_z=with_z), make_params(device, rect=rect)
    a = okada.compute(coords, params, compute_strain=True)
    b = okada.compute(coords, dict(params, opening=put(0.0, device)), compute_strain=True)
    assert all(bool(jnp.array_equal(u, v)) for u, v in zip(a, b))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_source_components_superpose(okada, device, with_z):
    coords = make_coords(device, with_z=with_z)
    shear = make_params(device, slip=3.0, rake=70.0)
    o = put(2.0, device)
    mixed = okada.compute(coords, dict(shear, opening=o), compute_strain=True)
    only_shear = okada.compute(coords, dict(shear, opening=put(0.0, device)), compute_strain=True)
    only_open = okada.compute(coords, dict(shear, slip=put(0.0, device), opening=o),
                              compute_strain=True)
    for m, a, b in zip(mixed, only_shear, only_open):
        assert bool(jnp.allclose(m, a + b, rtol=1e-10, atol=1e-14))


def test_opening_is_differentiable(okada, device):
    coords, params = make_coords(device, with_z=True), make_params(device)
    g = jax.grad(lambda o: jnp.sum(jnp.stack(okada.compute(coords, dict(params, opening=o),
                                                           compute_strain=False))))(put(1.5, device))
    assert bool(jnp.isfinite(g)) and float(g) != 0.0


def test_opening_agrees_between_the_1985_and_1992_paths(okada, device):
    coords = make_coords(device)
    params = dict(make_params(device), opening=put(2.0, device))
    a = okada.compute(coords, params, compute_strain=True)
    b = okada.compute(dict(coords, z=jnp.zeros_like(coords["x"])), params, compute_strain=True)
    assert all(bool(jnp.allclose(u, v, rtol=1e-9, atol=1e-12)) for u, v in zip(a, b))


def test_inflation_works_for_a_point_source_at_depth(okada, device):
    coords, params = make_coords(device, with_z=True), make_params(device, rect=False)
    f = lambda i: jnp.sum(jnp.stack(okada.compute(coords, dict(params, inflation=i),
                                                  compute_strain=True)))
    assert bool(jnp.isfinite(f(put(1.0, device))))
    assert float(jax.grad(f)(put(1.0, device))) != 0.0


def test_inflation_is_rejected_where_no_kernel_supports_it(okada, device):
    infl = put(1.0, device)
    with pytest.raises(ValueError, match="point source"):
        okada.compute(make_coords(device, with_z=True),
                      dict(make_params(device, rect=True), inflation=infl), compute_strain=False)
    with pytest.raises(ValueError, match="requires 'z'"):
        okada.compute(make_coords(device),
                      dict(make_params(device, rect=False), inflation=infl), compute_strain=False)


# ---------------------------------------------------------------------------
# v0.3.0: scalar parameters
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(1,), (3,), (2, 1)])
def test_non_scalar_parameters_are_rejected(okada, device, shape):
    """A (N,) parameter used to pair station i with source i without a word,
    and a (2, 1) one changed the shape of the output."""
    params = make_params(device)
    params["depth"] = jnp.broadcast_to(params["depth"], shape)
    with pytest.raises(ValueError, match="scalar") as exc:
        okada.compute(make_coords(device, n=3), params, compute_strain=False)
    assert "depth" in str(exc.value) and "jax.vmap" in str(exc.value)


def test_non_scalar_python_and_numpy_parameters_are_rejected(okada, device):
    for value in ([6.5, 7.0], np.array([6.5, 7.0])):
        params = dict(make_params(device), depth=value)
        with pytest.raises(ValueError, match="scalar"):
            okada.compute(make_coords(device, n=3), params, compute_strain=False)


@pytest.mark.parametrize("method", ["gradient", "hessian"])
def test_gradient_and_hessian_reject_non_scalar_parameters(okada, device, method):
    params = make_params(device)
    params["dip"] = params["dip"].reshape(1)
    kw = {"gradient": dict(arg="depth"), "hessian": dict(arg1="depth", arg2="dip")}
    with pytest.raises(ValueError, match="scalar"):
        getattr(okada, method)(make_coords(device, n=3), params,
                               compute_strain=False, **kw[method])


def test_non_scalar_parameters_are_rejected_under_jit(okada, device):
    """The check is on the static shape, so it fires at trace time."""
    coords = {"x": put([10.0], device), "y": put([-20.0], device)}
    params = dict(make_params(device), depth=put([6.5, 7.0], device))
    with pytest.raises(ValueError, match="scalar"):
        jax.jit(lambda p: okada.compute(coords, p, compute_strain=False))(params)


# ---------------------------------------------------------------------------
# v0.3.0: a traced Poisson's ratio
# ---------------------------------------------------------------------------
def _two_stations(device, with_z):
    coords = {"x": put([10.0, -35.0], device), "y": put([-20.0, 42.0], device)}
    if with_z:
        coords["z"] = put([-3.0, 0.0], device)
    return coords


def _sum_of_outputs(okada, coords, params, nu, strain=True):
    out = okada.compute(coords, params, compute_strain=strain, nu=nu)
    return sum(jnp.sum(o * (1.0 + 0.1 * i)) for i, o in enumerate(out))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_nu_can_be_differentiated(okada, device, with_z):
    """float(nu) used to raise ConcretizationTypeError under jax.grad.  With
    strains, so that the surface-only uzz = -(uxx + uyy) nu / (1 - nu) is in."""
    coords, params = _two_stations(device, with_z), make_params(device)
    g = jax.grad(lambda nu: _sum_of_outputs(okada, coords, params, nu))(0.25)
    h = 1e-6
    fd = (float(_sum_of_outputs(okada, coords, params, 0.25 + h))
          - float(_sum_of_outputs(okada, coords, params, 0.25 - h))) / (2 * h)
    assert abs(float(g) - fd) <= 1e-5 * abs(fd)


def test_nu_can_be_a_vmap_batch_dimension(okada, device):
    coords, params = _two_stations(device, True), make_params(device)
    nus = put([0.2, 0.25, 0.3], device)
    out = jax.vmap(lambda nu: jnp.stack(okada.compute(coords, params, nu=nu)))(nus)
    for i, nu in enumerate([0.2, 0.25, 0.3]):
        ref = jnp.stack(okada.compute(coords, params, nu=nu))
        assert bool(jnp.allclose(out[i], ref, rtol=1e-13, atol=1e-18))


def test_nu_can_be_a_jit_argument(okada, device):
    coords, params = _two_stations(device, False), make_params(device)
    f = jax.jit(lambda nu: jnp.stack(okada.compute(coords, params,
                                                   compute_strain=False, nu=nu)))
    for nu in (0.25, 0.3):
        ref = jnp.stack(okada.compute(coords, params, compute_strain=False, nu=nu))
        assert bool(jnp.allclose(f(nu), ref, rtol=1e-12, atol=1e-18))
    f(0.6)   # documented: a traced nu is not range-checked


def test_a_concrete_array_nu_is_still_checked(okada, device):
    with pytest.raises(ValueError, match="Poisson"):
        okada.compute(make_coords(device, n=3), make_params(device),
                      compute_strain=False, nu=put(0.6, device))


# ---------------------------------------------------------------------------
# v0.3.0: device placement without jax.core.Tracer
# ---------------------------------------------------------------------------
def test_python_number_parameters_with_traced_coordinates(okada, device):
    """Only tracers supply a device here; `_concrete_device` must skip them."""
    params = {k: float(v) for k, v in make_params(device).items()}
    f = jax.jit(lambda x, y: okada.compute({"x": x, "y": y}, params,
                                           compute_strain=False)[2])
    x, y = put([10.0, -35.0], device), put([-20.0, 42.0], device)
    ref = okada.compute({"x": x, "y": y}, params, compute_strain=False)[2]
    got = f(x, y)
    assert got.devices() == {device}
    assert bool(jnp.allclose(got, ref, rtol=1e-12, atol=1e-18))


def test_concrete_parameters_behind_a_traced_coordinate(okada, device):
    """The first input is a tracer, the later ones concrete arrays."""
    params = dict(make_params(device), slip=5.62)   # one Python number among them
    f = jax.jit(lambda x: okada.compute({"x": x, "y": x}, params,
                                        compute_strain=False)[0])
    x = put([10.0, -35.0], device)
    ref = okada.compute({"x": x, "y": x}, params, compute_strain=False)[0]
    assert bool(jnp.allclose(f(x), ref, rtol=1e-12, atol=1e-18))


def test_concrete_device_skips_tracers():
    from OkadaJAX.okadawrapper import _concrete_device
    cpu = jax.devices("cpu")[0]
    a = jax.device_put(jnp.ones(2), cpu)
    assert _concrete_device([1.0, a]) == cpu
    assert _concrete_device([]) is None
    seen = []
    jax.jit(lambda t: seen.append(_concrete_device([t])) or t)(a)
    jax.jit(lambda t: seen.append(_concrete_device([t, a])) or t)(a)
    assert seen == [None, cpu]


# ---------------------------------------------------------------------------
# v0.3.0: mixed coordinate x parameter derivatives come from gradient()
# ---------------------------------------------------------------------------
def test_mixed_coordinate_parameter_derivatives_come_from_gradient(okada, device):
    coords, params = _two_stations(device, True), make_params(device)
    got = jnp.stack(okada.gradient(coords, params, "depth", compute_strain=True)[3:6])
    h = 1e-5 * 6.5

    def u_x(v):
        return jnp.stack(okada.gradient(coords, dict(params, depth=put(v, device)),
                                        "x", compute_strain=False))

    fd = (u_x(6.5 + h) - u_x(6.5 - h)) / (2 * h)
    assert bool(jnp.allclose(got, fd, rtol=1e-5, atol=1e-5 * float(jnp.max(jnp.abs(fd)))))


# ---------------------------------------------------------------------------
# v0.3.0: a source above the surface is flagged with IRET = 2
# ---------------------------------------------------------------------------
def _stations_with_epicentre(device, with_z):
    """One station exactly above (x_fault, y_fault) = (3, -11), where a source
    above the surface used to give NaN with IRET = 0."""
    coords = {"x": put([3.0, 50.0, -20.0, 3.0], device),
              "y": put([-11.0, 30.0, 40.0, -60.0], device)}
    if with_z:
        coords["z"] = put([0.0, -1.0, -3.0, 0.0], device)
    return coords


ABOVE_SURFACE_CASES = {
    # name: (rect, fault_origin, overrides)
    "point":            (False, "topleft", dict(depth=-1.0)),
    "rect-topleft":     (True,  "topleft", dict(depth=-2.0)),
    "rect-center":      (True,  "center",  dict(depth=10.0)),   # top at 10 - 23 sin 57
    "rect-negative-sd": (True,  "topleft", dict(depth=5.0, dip=-57.0)),  # "lower" edge up
}


@pytest.mark.parametrize("case", sorted(ABOVE_SURFACE_CASES))
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_source_above_the_surface_is_flagged(okada, device, case, with_z):
    rect, origin, over = ABOVE_SURFACE_CASES[case]
    coords = _stations_with_epicentre(device, with_z)
    params = make_params(device, rect=rect, **over)
    out, iret = okada.compute(coords, params, compute_strain=True,
                              fault_origin=origin, return_iret=True)
    assert bool(jnp.all(iret == 2)), iret
    assert all(bool(jnp.all(u == 0.0)) for u in out)
    plain = okada.compute(coords, params, compute_strain=False, fault_origin=origin)
    assert all(bool(jnp.all(u == 0.0)) for u in plain)
    # NaN must not leak into the gradient from the discarded computation
    grads = jax.grad(lambda p: sum(jnp.sum(u) for u in okada.compute(
        coords, p, compute_strain=True, fault_origin=origin)))(params)
    for k, g in grads.items():
        assert bool(jnp.isfinite(g)) and float(g) == 0.0, k


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_a_fault_that_just_reaches_the_surface_is_computed(okada, device, with_z):
    """Top edge at z = 0 exactly (topleft, depth = 0), or up to rounding
    (center, depth = width/2 * sin(dip)), is computed as before."""
    coords = make_coords(device, with_z=with_z, n=3)
    width = 46.0
    for dip in (5.0, 26.9, 41.5, 63.4, 85.3):
        for origin, depth in (("topleft", 0.0),
                              ("center", width / 2 * np.sin(np.radians(dip)))):
            params = make_params(device, dip=dip, depth=float(depth), width=width)
            out, iret = okada.compute(coords, params, compute_strain=False,
                                      fault_origin=origin, return_iret=True)
            assert not bool(jnp.any(iret == 2)), (dip, origin)
            assert any(bool(jnp.any(u != 0.0)) for u in out)


def test_a_point_source_at_zero_depth_is_not_flagged(okada, device):
    _, iret = okada.compute(make_coords(device, with_z=True, n=3),
                            make_params(device, rect=False, depth=0.0),
                            compute_strain=False, return_iret=True)
    assert not bool(jnp.any(iret == 2))


def test_above_surface_sources_in_a_vmap_batch_are_zeroed_individually(okada, device):
    coords = _stations_with_epicentre(device, with_z=True)
    base = make_params(device, rect=False)
    depths = put([-1.0, 5.0, -2.0, 8.0], device)

    def one(d):
        out, iret = okada.compute(coords, dict(base, depth=d), compute_strain=True,
                                  return_iret=True)
        return jnp.stack(out), iret

    out, iret = jax.vmap(one)(depths)
    for i, d in enumerate([-1.0, 5.0, -2.0, 8.0]):
        if d < 0:
            assert bool(jnp.all(iret[i] == 2)) and bool(jnp.all(out[i] == 0.0))
        else:
            ref, ref_iret = one(depths[i])
            assert bool(jnp.array_equal(iret[i], ref_iret))
            assert bool(jnp.allclose(out[i], ref, rtol=1e-13, atol=1e-18))


def test_above_surface_flag_traces_under_jit(okada, device):
    coords = _stations_with_epicentre(device, with_z=False)
    params = make_params(device, rect=False)
    f = jax.jit(lambda d: okada.compute(coords, dict(params, depth=d),
                                        compute_strain=False, return_iret=True))
    out, iret = f(-1.0)
    assert bool(jnp.all(iret == 2)) and all(bool(jnp.all(u == 0.0)) for u in out)
    out, iret = f(6.5)
    assert not bool(jnp.any(iret == 2))


# ---------------------------------------------------------------------------
# v0.3.0: only float32 and float64 are computed in
# ---------------------------------------------------------------------------
# float16 and bfloat16 lose too many digits for these formulae, and complex
# input is not meaningful.  They are refused with a ValueError naming the
# input, rather than promoted.  Integer and boolean inputs are still promoted.
UNSUPPORTED_DTYPES = [jnp.float16, jnp.bfloat16, jnp.complex64, jnp.complex128]


@pytest.mark.parametrize("dtype", UNSUPPORTED_DTYPES, ids=lambda d: jnp.dtype(d).name)
@pytest.mark.parametrize("where", ["coords", "params"])
def test_unsupported_dtypes_are_rejected(okada, device, dtype, where):
    coords, params = make_coords(device), make_params(device)
    if where == "coords":
        coords["y"] = coords["y"].astype(dtype)
        label = "coords['y']"
    else:
        params["dip"] = params["dip"].astype(dtype)
        label = "params['dip']"
    with pytest.raises(ValueError, match="float32 or float64") as e:
        okada.compute(coords, params)
    assert label in str(e.value) and jnp.dtype(dtype).name in str(e.value)


@pytest.mark.parametrize("dtype", [np.float16, np.complex128], ids=lambda d: np.dtype(d).name)
def test_unsupported_numpy_dtypes_are_rejected(okada, device, dtype):
    coords, params = make_coords(device), make_params(device)
    coords["x"] = np.asarray(coords["x"]).astype(dtype)
    with pytest.raises(ValueError, match=r"coords\['x'\]"):
        okada.compute(coords, params)


def test_a_complex_python_number_is_rejected(okada, device):
    coords, params = make_coords(device), make_params(device)
    params["rake"] = 30.0 + 1.0j
    with pytest.raises(ValueError, match=r"params\['rake'\]"):
        okada.compute(coords, params)


def test_unsupported_dtypes_are_rejected_under_jit(okada, device):
    coords, params = make_coords(device), make_params(device)
    with pytest.raises(ValueError, match="float32 or float64"):
        jax.jit(lambda y: okada.compute(dict(coords, y=y), params)[0])(
            coords["y"].astype(jnp.bfloat16))


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_], ids=lambda d: jnp.dtype(d).name)
def test_integer_and_boolean_inputs_are_still_promoted(okada, device, dtype):
    coords, params = make_coords(device), make_params(device)
    params["opening"] = put(1, device, dtype)
    out = okada.compute(coords, params, compute_strain=False)
    assert all(t.dtype == jnp.float64 for t in out) and finite(out)


def test_the_float32_warning_names_float32(okada, device):
    coords = make_coords(device, dtype=jnp.float32)
    params = make_params(device, dtype=jnp.float32)
    with pytest.warns(UserWarning, match="running in float32") as w:
        okada.compute(coords, params, compute_strain=False)
    assert not any("float16" in str(m.message) or "bfloat16" in str(m.message) for m in w)
