# OkadaJAX

[![tests](https://github.com/msomeya1/OkadaJAX/actions/workflows/test.yml/badge.svg)](https://github.com/msomeya1/OkadaJAX/actions/workflows/test.yml)

`OkadaJAX` provides JAX implementations of FORTRAN subroutines that calculate displacements and strains (spatial derivatives of displacements) due to a point source or a rectangular fault (Okada 1985, 1992).
It is the JAX counterpart of [OkadaTorch](https://github.com/msomeya1/OkadaTorch) and shares its interface.

**Features**
- **The whole code is differentiable**: the gradient with respect to the input can be easily computed using automatic differentiation (AD), allowing for flexible gradient-based optimization.
- **No for-loop over observation stations and sources**: vectorization allows rapid calculation for multiple stations and sources.
- **Compatible with `jax.jit`, `jax.vmap` and `jax.grad`**, and so with libraries built on them such as Optax and NumPyro.



**References**
- Okada, Y. (1985). Surface deformation due to shear and tensile faults in a half-space. Bulletin of the seismological society of America, 75(4), 1135-1154.
https://doi.org/10.1785/BSSA0750041135
- Okada, Y. (1992). Internal deformation due to shear and tensile faults in a half-space. Bulletin of the seismological society of America, 82(2), 1018-1040.
https://doi.org/10.1785/BSSA0820021018
- [Program to calculate deformation due to a fault model DC3D0 / DC3D](https://www.bosai.go.jp/information/dc3d_e.html) (NIED website) 


Programs published in this repository are different from the original programs published on the NIED website.




If you use `OkadaJAX` in your study, please consider citing the following preprint, which describes the method shared by `OkadaTorch` and `OkadaJAX`.
- Masayoshi Someya, Taisuke Yamada, Tomohisa Okazaki. OkadaTorch: A Differentiable Programming of Okada Model to Calculate Displacements and Strains from Fault Parameters, arXiv preprint (2025). https://arxiv.org/abs/2507.17126


If you find any bugs when using `OkadaJAX`, please let us know.


## Install

Execute:
```shell
git clone https://github.com/msomeya1/OkadaJAX.git
cd OkadaJAX
pip install .
```

To run the example notebooks as well, execute:
```shell
pip install ".[examples]"
```

This installs the CPU build of JAX. For a GPU, install JAX for your CUDA version first, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

Confirmed to work with JAX 0.6.0 (CPU and CUDA 12) on Python 3.13.



## Usage

Okada (1985, 1992) provides four subroutines:
- `SPOINT` (Okada 1985): Calculate displacements and strains at the surface ($z=0$) created by a point source.
- `SRECTF` (Okada 1985): Calculate displacements and strains at the surface ($z=0$) created by a rectangular fault.
- `DC3D0` (Okada 1992): Same as `SPOINT`, but under the surface ($z\leq0$).
- `DC3D` (Okada 1992): Same as `SRECTF`, but under the surface ($z\leq0$).


||At Surface (Okada 1985)|Under Surface (Okada 1992)|
|-|-|-|
|Point Source|`SPOINT`|`DC3D0`|
|Rectangular Fault|`SRECTF`|`DC3D`|


We have ported all of these subroutines into JAX, together with a convenient wrapper class, `OkadaWrapper`.

```python
import jax
jax.config.update("jax_enable_x64", True)   # see Remark 1
import jax.numpy as jnp
from OkadaJAX import OkadaWrapper

okada = OkadaWrapper()
X, Y = jnp.meshgrid(jnp.linspace(-100.0, 100.0, 51), jnp.linspace(-100.0, 100.0, 51))
coords = {"x": X, "y": Y}                    # add "z" (<= 0) for the Okada (1992) formulae
params = {"x_fault": 0.0, "y_fault": 0.0, "depth": 5.0, "length": 50.0, "width": 20.0,
          "strike": 30.0, "dip": 45.0, "rake": 90.0, "slip": 2.0}

ux, uy, uz = okada.compute(coords, params, compute_strain=False)
d_ux_d_dip = okada.gradient(coords, params, arg="dip", compute_strain=False)[0]
```

The functions and `OkadaWrapper` have the same interface as in `OkadaTorch`, with JAX arrays in place of tensors, so its documentation applies here too:
- `SPOINT` and `SRECTF`: [OkadaTorch docs/Okada1985.md](https://github.com/msomeya1/OkadaTorch/blob/main/docs/Okada1985.md)
- `DC3D0` and `DC3D`: [OkadaTorch docs/Okada1992.md](https://github.com/msomeya1/OkadaTorch/blob/main/docs/Okada1992.md)
- `OkadaWrapper`: [OkadaTorch docs/OkadaWrapper.md](https://github.com/msomeya1/OkadaTorch/blob/main/docs/OkadaWrapper.md)

Mixed second derivatives, once by a station coordinate and once by a source parameter, are obtained with `gradient(coords, params, arg=<parameter>, compute_strain=True)` (see `OkadaWrapper.hessian` in the `OkadaWrapper` documentation).

The example notebooks `1_*.ipynb` to `7_*.ipynb` cover the same ground for `OkadaJAX`.



## Differences from the original formulae

`SPOINT`, `SRECTF`, `DC3D0` and `DC3D` are essentially faithful ports of the original FORTRAN subroutines. They depart from the original implementation in the points listed below, so that the gradients are computed correctly and the results in `float32` are as accurate as possible.
Away from the cases listed here the outputs agree with the original programs to rounding error; this is tested against reference output of the FORTRAN programs to a tolerance of $10^{-9}$.

1. **No separate formulae for vertical faults (0.3.0).** Okada's formulae for a rectangular fault contain terms proportional to $1/\cos\delta$, where $\delta$ is the dip, so the original `SRECTF` and `DC3D` switch to a separate set of formulae when the fault is vertical. This gives the correct values, but it does not suit automatic differentiation: the formulae for a vertical fault do not contain $\delta$, so they give no derivative with respect to `dip`, and close to vertical the general formulae lose accuracy in `float32` and in the derivatives. Here these terms are evaluated from algebraically equivalent expressions that never divide by $\cos\delta$. One set of formulae covers every dip, and at $\cos\delta = 0$ it reduces to Okada's formulae for a vertical fault. The derivation of the expressions is given in [OkadaTorch docs/NearVerticalFaults.md](https://github.com/msomeya1/OkadaTorch/blob/main/docs/NearVerticalFaults.md). See also [Remark 4](#nearly-vertical-faults).
2. **$\cos\delta$ is not rounded to zero (0.3.0).** The original `DC3D0` and `DC3D` replace $\cos\delta$ by 0 and $\sin\delta$ by ±1 when $|\cos\delta| < 10^{-6}$, and up to version 0.2.2 `OkadaWrapper` did the same. With the expressions above this is unnecessary, and it made the outputs discontinuous in `dip`. For dips within $10^{-6}$ rad of vertical (but not exactly vertical) the outputs therefore differ from the original programs, and from version 0.2.2, by the order of $|\cos\delta|$ in relative terms, which is the error of the rounding.
3. **$R + \xi$ and $R + \eta$ without cancellation (0.2.2).** For $\xi < 0$, $R + \xi$ is computed as $(\eta^2 + q^2)/(R - \xi)$, and likewise $R + \eta$ as $(\xi^2 + q^2)/(R - \eta)$ for $\eta < 0$. The two forms are identical in exact arithmetic; the original one loses all digits near the extension of a fault edge.
4. **One threshold for all four corners (0.2.2), relative to the size of the fault (0.2.0).** Terms that diverge on the extension of a fault edge and cancel between corners are set to zero there, as in the original, but with a threshold shared by the four corners and proportional to the machine epsilon and the fault dimensions. The original uses a separate test at each corner and absolute tolerances, so one corner could drop a term that its partner kept, and the result depended on the unit of length.
5. **All three dislocation components are always evaluated (0.2.0).** The original skips the strike-slip, dip-slip or tensile block when its dislocation is zero. The skipped block also carries the derivative with respect to that dislocation, so skipping it gave wrong gradients at `slip = 0` or `rake = 0`.
6. **Arctangents with a vanishing denominator (0.2.1).** $\arctan(a/b)$ is set to zero where $b = 0$, as in the original, but its derivative there is finite and is now computed through $\arctan(u) = \mathrm{sign}(u)\,\pi/2 - \arctan(1/u)$.
7. **Singular stations (0.2.0).** At stations on a fault edge the output is exactly zero and `IRET` reports them, as in `DC3D`; `SRECTF` and `SPOINT` use the same test, which the 1985 programs did not have.
8. **Sources above the surface (0.3.0).** `OkadaWrapper` returns zero with `IRET = 2` at every station when any part of the source lies above the surface. The original programs, and the low-level functions here, evaluate the formulae regardless, which gives meaningless values and `NaN` at isolated stations.

Items 3 to 8 change the result only at or next to singular stations, for sources above the surface, and in the derivatives. Items 1 and 2 change it only where the original programs lose accuracy.


## Remark 1: float64 must be enabled

**JAX uses `float32` unless `float64` is enabled**, and without it a `float64` numpy array is silently truncated to `float32`. Enable it once, at the start of the program, before any array is created:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

`OkadaJAX` does not do this for you, because it changes the behaviour of every JAX computation in the process. A warning is displayed if `OkadaJAX` runs in `float32`; see Remark 4 for what that costs.

For Hamiltonian Monte Carlo the difference was not a matter of a few digits. In `7_OkadaWrapper_Bayesian_demo.ipynb`, measured before the `float32` accuracy improvements reflected in Remark 4 and not re-measured since, NUTS run in `float32` adapted its step size down to about `1e-7` and hit the maximum tree depth (1023 leapfrog steps) on every sample: rounding errors in the gradient and in the energy prevented it from integrating a usable trajectory. 10,000 samples took two hours and gave an effective sample size of only 20 to 30. In `float64` the same run takes about five minutes, with a step size of about `6e-2`, roughly 20 leapfrog steps per sample, and an effective sample size in the thousands.

`OkadaWrapper` accepts plain Python numbers and numpy arrays as well as JAX arrays; they are cast to one floating dtype and placed on the same device as the rest of the inputs.


## Remark 2: Vectorization

Stations are vectorized directly: pass `x,y(,z)` as arrays of any shape (they must all have the same shape), 
and the returned displacements and strains have the same shape.

Sources are not vectorized directly: every source parameter must be a scalar. 
Multiple sources are handled by `jax.vmap`, and since the Okada solution 
is linear with respect to source, summation over the batch dimension provides 
the multi-source solution:

```python
keys = ["x_fault", "y_fault", "depth", "length", "width", "strike", "dip", "rake", "slip"]

def one_fault(values):
    return okada.compute(coords, dict(zip(keys, values)), compute_strain=False)[2]

uz = jax.vmap(one_fault)(faults).sum(0)     # faults: an (n_faults, 9) array
```

If the whole batch does not fit in memory, `jax.lax.map(one_fault, faults, batch_size=n)` evaluates it `n` sources at a time.

`3_OkadaWrapper_compute.ipynb` works this through with the slip distribution of the 2011 Tohoku-oki earthquake.


## Remark 3: Coordinate System and Notation



The coordinate system used in functions `SPOINT`, `SRECTF`, `DC3D0` and `DC3D` is defined so that 
- the x-axis is parallel to the strike direction of the fault, 
- the z-axis is vertically upward, 
- and the y-axis is determined so that the entire system is right-handed.

However, `OkadaWrapper` uses a Cartesian coordinate system in which east is x, north is y, and up is z.




Also, the original FORTRAN subroutines and their JAX implementations use uppercase variables (e.g., `UX`), while the OkadaWrapper uses lowercase variables (e.g., `ux`), but there is no particular difference between them (**except for the coordinate system difference noted above**). 
For example,
- `U1`, `UX`, and `ux` all represent the x component of the displacement.
- `U12`, `UXY`, and `uxy` all represent the x component of the displacement differentiated by y. 

> [!NOTE]
> `Uij` or `uij` means $\frac{\partial U_i}{\partial x_j}$ or $\frac{\partial u_i}{\partial x_j}$, respectively ($i,j=x,y,z$).
> In other words, the first index represents the component of displacement, and the second one represents which variable to differentiate.
> `Uij` is the displacement gradient and is not symmetrized; the strain tensor is $(U_{ij} + U_{ji})/2$.

The derivatives are returned in a different order by the 1985 and 1992 functions, as in the original programs: `SPOINT` and `SRECTF` return `U11, U12, U21, U22, U31, U32` (grouped by the component of displacement), while `DC3D0` and `DC3D` return `UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ` (grouped by the variable to differentiate). `OkadaWrapper` always uses the latter order.


## Remark 4: Precision

In `float32`, the displacements differ from `float64` by about $3 \times 10^{-6}$ and their derivatives with respect to the source parameters by up to about $2 \times 10^{-5}$ for the fault in `6_OkadaWrapper_optimization.ipynb` (218 km × 46 km, 625 stations), both relative to the largest value of each component, which may be acceptable alongside neural network models. `float64` is recommended when precise gradients are required (e.g., gradient-based optimization), for small faults far from the stations, and for shallow faults (see below).


### Small faults far from the stations

The displacement due to a rectangular fault is a sum of four terms, one for each corner of the fault. When the fault is small compared with its distance to the stations, these terms nearly cancel, and the `float32` error grows as the fault gets smaller. The largest `float32` error, relative to the largest displacement, for stations on a 600 km × 600 km grid (5 km spacing):

| Fault (length × width, depth) | Error, dip 20° | Error, dip 80° |
|-|-|-|
| 100 km × 50 km, 5 km | 0.0002% | 0.0003% |
| 5 km × 5 km, 20 km | 0.001% | 0.002% |
| 1 km × 1 km, 30 km | 0.06% | 0.09% |

**Use `float64` for slip inversions with many small patches.**


### Nearly vertical faults

Okada's formulae for a rectangular fault contain terms proportional to $1/\cos(\text{dip})$ and $1/\cos^2(\text{dip})$. Each of them diverges as the fault becomes vertical, although their sum stays finite. The original FORTRAN programs therefore switch to a separate set of formulae for a vertical fault (`DC3D` when $|\cos(\text{dip})| < 10^{-6}$, `SRECTF` only when $\cos(\text{dip})$ is exactly zero), which gives the correct values.

Ported as they are, these formulae cause two problems. First, the formulae for a vertical fault do not contain the dip, so automatic differentiation cannot take the derivative with respect to `dip` from them. Second, close to vertical the general formulae subtract large terms from each other, which costs accuracy in `float32` and in the derivatives.

Since version 0.3.0 these terms are computed from equivalent expressions that never divide by $\cos(\text{dip})$ (see [OkadaTorch docs/NearVerticalFaults.md](https://github.com/msomeya1/OkadaTorch/blob/main/docs/NearVerticalFaults.md)). One set of formulae now covers every dip, and a nearly vertical fault needs no special care:

- In `float64`, the displacements, the strains and their derivatives with respect to `dip` agree with a 100-digit evaluation of Okada's formulae to $10^{-11}$ or better for $|\cos(\text{dip})|$ between $10^{-12}$ and $10^{-1}$.
- `float32` is as accurate next to vertical as at any other dip. For the 100 km × 50 km fault of the table above the error is 0.0002% at dip = 89°, 89.9°, 89.99° and 90° alike; up to version 0.2.2 it was 0.03%, 2% and 200% at the first three. (At 89.99° one station of that grid lies 0.9 m from the upward continuation of the fault plane and is off by 0.01%. A station this close to the plane of the fault is affected in `float32` at any dip; see the following subsections.)
- The outputs and all their derivatives are continuous in `dip` through 90°. A dip within $10^{-6}$ rad of vertical is no longer rounded to exactly vertical.

Versions 0.2.0 to 0.2.2 took the gradient near vertical from the formulae for an inclined fault at a slightly rotated dip. Within about 0.06° of vertical this limited all gradients to an accuracy of about 0.1%, and within about $6 \times 10^{-5}$ degrees of vertical (but not at 90° itself) the derivative with respect to `dip` could be wrong by several percent to tens of percent, and the second derivative by more than an order of magnitude. If you sample or optimize `dip` near 90° with an older version, please upgrade.


### Faults that reach the surface

When `depth = 0` (`fault_origin="topleft"`), i.e., the upper edge of the fault reaches the surface, the displacement at points on the fault trace is finite, but the gradient is not (typically `NaN`). To avoid issues with gradients, we set the output at such points to exactly zero and report them with `IRET = 1` (`okada.compute(..., return_iret=True)` returns `(out, iret)`).

In practice, this issue occurs within a finite-width zone around the trace. When computing displacements on a dense grid (e.g., seafloor displacement for tsunami simulations), some grid points may fall within this zone. The width of the zone depends on machine epsilon (and hence on the dtype). For `float64`, the width is on the order of nanometers, so this problem is practically negligible. For `float32`, however, the width is on the order of meters, meaning that some grid points may return zero displacement despite the true value being finite.

In `float32`, just outside this zone, up to about $2 \times 10^{-5}$ times the size of the fault from the trace (about 2 m for a 100 km fault), a station can lose track of which side of the fault it is on. Its displacement is then wrong by up to the order of the slip (0.8 × slip in our tests), and it is not flagged (`IRET = 0`). The same happens with `DC3D` at stations at depth this close to the fault plane. In `float64` this zone, too, is only nanometers wide. Therefore, **`float64` is recommended for faults that may reach the surface.**


### Stations on the extension of a fault edge

These limitations apply in `float64` as well.

- Gradients are correct exactly on the extension of a fault edge (e.g., the along-strike extension of a surface trace) and at a distance from it, but at distances of about $10^{-13}$ to $10^{-10}$ times the size of the fault, rounding errors are amplified and the gradients lose digits. Relative to the largest gradient among nearby stations the error stayed below 1% in our tests, but at a station far from the fault, where the gradients themselves are small, it can be as large as the gradient.
- The Hessian with respect to the station coordinates is finite but wrong at stations that lie in the plane of the fault (or its continuation) level with one of its ends along strike ($\xi = q = 0$): the mixed second derivative along and across strike is wrong by order one, and so is every component of the Hessian in `x, y` that contains it. The gradients there are correct.



## Remark 5: Performance Hint

**Wrap the computation in [`jax.jit`](https://docs.jax.dev/en/latest/jit-compilation.html).** Without it, JAX dispatches the several hundred operations of the kernel one at a time; with it, they are compiled into a single program. For example, one step of the gradient-based optimization in `6_OkadaWrapper_optimization.ipynb` (625 stations) takes about 260 ms without `jax.jit` and about 2 ms with it:

```python
loss_and_grad = jax.jit(jax.value_and_grad(loss))
```

The first call compiles, which takes a few seconds; later calls with the same array shapes reuse the compiled program. NumPyro's NUTS compiles the model itself, so nothing extra is needed there.

`okada.compute` can also be jitted directly. Its Python arguments (`compute_strain`, `is_degree`, `fault_origin`, `return_iret`) must then be fixed, with `static_argnames` or `functools.partial`; `nu` may be traced:

```python
compute = jax.jit(okada.compute, static_argnames=("compute_strain", "fault_origin"))
ux, uy, uz = compute(coords, params, compute_strain=False)
```


## License

[MIT LICENSE](LICENSE). 

This covers the JAX implementation in this repository and not the original NIED programs.

## Version history

See [CHANGELOG.md](CHANGELOG.md).

## Use of AI tools

Since version 0.2.0, [Claude Code](https://claude.com/claude-code) (with the Claude Fable and Claude Opus models of Anthropic) has been used to assist with the development of the code, the tests and the documentation.
