"""Under jit, the branch masks of `_atan_ratio` may be evaluated more than once with different rounding."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OkadaJAX import SRECTF


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_equals_eager_where_the_arctangent_switches_form(dtype):
    # Dip 45 and a surface rupture: |num| = |den| in the A5 arctangent along the
    # whole trace line.  One corner used to lose pi/4 (0.125 x slip) under jit.
    dip = jnp.deg2rad(jnp.asarray(45.0, dtype))
    sd, cd = jnp.sin(dip), jnp.cos(dip)
    y0 = np.asarray(50.0 * np.cos(np.pi / 4), dtype)
    x, y = (jnp.asarray(a.ravel(), dtype) for a in np.meshgrid(
        [-1000.0, -100.0, -10.0, 110.0, 200.0], y0 + np.arange(-60, 61) * np.spacing(y0)))
    dep = jnp.asarray(50.0 * np.sin(np.pi / 4), dtype)
    # The source parameters are arguments, not constants: closing over them
    # changes what XLA fuses, and the old code then passed by luck.
    f = lambda x, y, dep, sd, cd: jnp.stack(
        SRECTF(0.5, x, y, dep, 100.0, 50.0, sd, cd, 1.0, 0.0, 0.0))
    args = (x, y, dep, sd, cd)
    assert np.abs(np.asarray(jax.jit(f)(*args) - f(*args))[:3]).max() < 1e-3
