# Changelog

Changes in each release of `OkadaJAX`. "Remark" refers to the remarks in [README.md](README.md).

## 0.3.0

- **Nearly vertical faults**
  - The terms of the rectangular-fault solutions that contain $1/\cos(\text{dip})$ are now computed from equivalent expressions that never divide by $\cos(\text{dip})$, and one set of formulae covers every dip. Near vertical, the `float64` values and gradients are accurate, `float32` no longer breaks down (it was 2% wrong at dip = 89.9° and 200% at 89.99° for a 100 km fault), and the outputs and all their derivatives are continuous in `dip`. See Remark 4, "Differences from the original formulae" in the README and [the derivation](https://github.com/msomeya1/OkadaTorch/blob/main/docs/NearVerticalFaults.md) in the `OkadaTorch` repository.
  - The surrogate gradient of 0.2.0 to 0.2.2 is gone. Within about 0.06° of vertical it limited all gradients to an accuracy of about 0.1%, and within about $6 \times 10^{-5}$ degrees of vertical (but not at 90° itself) the derivative with respect to `dip` could be wrong by several percent to tens of percent.
  - **Changed results:** $\cos(\text{dip})$ is no longer rounded to zero. For dips within $10^{-6}$ rad of vertical (but not exactly vertical) the outputs differ from 0.2.2, and from the original FORTRAN, by the order of $|\cos(\text{dip})|$ in relative terms. This applies to `OkadaWrapper`, `DC3D0` and `DC3D`; `SPOINT` and `SRECTF` take the sine and cosine of the dip as given and did not round them.
- **`OkadaWrapper`**
  - **Changed results:** a source any part of which lies above the surface now gives zero at every station with `IRET = 2`. It used to be evaluated anyway, which gave meaningless values and `NaN` at isolated stations. A fault that just reaches the surface is computed as before. The low-level functions still do not check the depth.
  - **Changed behavior:** every value of `params` must be a scalar (0-dim); otherwise a `ValueError` is raised. A non-scalar parameter used to be broadcast silently against the stations. For several sources, use `jax.vmap` (Remark 2).
  - **Changed behavior:** floating-point inputs must be `float32` or `float64`. `float16`, `bfloat16` and complex inputs raise a `ValueError`. Integer inputs are converted to a floating dtype as before.
  - `nu` may be a tracer, so it can be estimated or be a batch dimension of `jax.vmap`. A traced `nu` is not range-checked; a concrete value is checked as before.
  - No longer depends on the internal API `jax.core.Tracer`.
  - The `float32` warning no longer mentions nearly vertical faults.
- **Performance**
  - A jit-compiled evaluation on a GPU is up to 22% faster than in 0.2.2 and at most 3% slower (`float64`, 625 and 40,000 stations, with and without the gradient; A100). On the CPU it is 1 to 19% slower at 625 stations and 1 to 7% slower at 40,000 stations (displacements, with and without their gradient). Compilation time is unchanged within 5%.
- **Documentation**
  - Remark 4 rewritten for nearly vertical faults. A new section, "Differences from the original formulae", lists where the results differ from the original FORTRAN programs.
  - The version history moved from README.md to this file.
- **Added tests** against a 100-digit evaluation of Okada's formulae near vertical, and for continuity in `dip`, `float32` and Hessians near vertical. Agreement with the original FORTRAN output is unchanged within its tolerance of $10^{-9}$ (on the rows where the FORTRAN rounds the dip to vertical, the vertical dip is given).

## 0.2.2

- **Displacement fixes**
  - Displacements and strains were wrong near the along-strike extension of the upper or lower edge of a rectangular fault. For a fault that reaches the surface, this is the trace and its extension. The error was up to about 0.3 × slip. In `float64` only stations within about a centimeter of that line were affected (100 km fault), but in `float32` the zone was meters to hundreds of meters wide, and it also reached stations far along strike from a shallow buried fault. Two causes, both fixed:
    - $R + \xi$ and $R + \eta$ lose all their digits there. They are now computed as $(\eta^2 + q^2)/(R - \xi)$ for $\xi < 0$, and likewise for $\eta$.
    - Some terms diverge at each corner of the fault and cancel between corners. They were set to zero corner by corner, each with its own threshold, so one could be dropped while its partner was kept. All four corners now share one threshold.
  - With `z` given (`DC3D`), stations at the surface within about 1 mm (`float64`) or 20 m (`float32`) of the trace of a fault that reaches the surface could return `NaN` or `inf` without being reported as singular. The same two changes were made there.
  - Under `jax.jit` on the CPU with `compute_strain=True`, the displacements could be off by up to 1/8 of the slip where the two arguments of an arctangent are equal in size, typically along the line of the trace of a fault that reaches the surface and dips at exactly 45°. This was introduced in 0.2.1: the compiled code evaluated one comparison twice, and the two results could disagree by rounding.
- **Gradient fixes**
  - At stations in the plane of the fault (or its continuation) level with one of its ends along strike ($\xi = q = 0$), reverse-mode differentiation (`jax.grad`) returned `NaN`, and forward-mode differentiation, which `OkadaWrapper.gradient` uses, returned a wrong value without warning. A term linear in $\xi$ was missing from the derivative. Both modes are now correct, also for stations within rounding error of such a point.
  - Without `z` (`SRECTF`), gradients at stations exactly on the along-strike extension of a surface trace were wrong by 10% or more. Fixed.
- **`float32` accuracy**
  - As a result of the displacement fixes, `float32` is much closer to `float64` than before: for the fault in `6_OkadaWrapper_optimization.ipynb` the largest difference in the displacements fell from about 0.2% to about $3 \times 10^{-6}$. The numbers in Remark 4 were measured again.
- **Known limitations, now documented in Remark 4**
  - In `float32`, the displacements break down for nearly vertical faults (a few percent at dip = 89.9° and worse closer to 90°, for a 100 km fault). dip = 90° itself is accurate.
  - In `float32`, a station within about $2 \times 10^{-5}$ times the size of the fault from a surface trace (2 m for a 100 km fault) can be placed on the wrong side of the fault, without being reported as singular.
  - Gradients lose digits at distances of about $10^{-13}$ to $10^{-10}$ times the size of the fault from the extension of a fault edge. They are correct exactly on it and further away.
  - The Hessian with respect to the station coordinates is finite but wrong at $\xi = q = 0$. It was `NaN` before, so this is now harder to notice.
- **Performance**
  - A jit-compiled evaluation of the displacements and their gradient is about 10 to 20% slower at 625 stations (3% at 40,000 stations); with strains, 1 to 8%.
- **Added tests** for the fixes above. Agreement with the original FORTRAN output is unchanged within its tolerance of $10^{-9}$; the tolerance of the GPU–CPU comparison was relaxed from $10^{-11}$ to $10^{-10}$.

## 0.2.1

- **Gradient fixes**
  - Gradients were wrong at stations on the extension of a fault edge or of the fault plane, where one of the fault coordinates ($\xi$, $\eta$, $q$) is exactly zero. This happens for a whole row of grid stations when the fault corners lie on the grid. Two causes, both fixed:
    - Arctangents of the form $\arctan(a/b)$ are set to zero where $b = 0$, as in the original FORTRAN, but their derivative there is finite. It was returned as zero; it is now computed through $\arctan(u) = \mathrm{sign}(u)\,\pi/2 - \arctan(1/u)$, an idea taken from [geodef](https://github.com/ericlindsey/geodef).
    - Coordinates within rounding error of zero are snapped to exactly zero, and the snapping discarded their gradient. It now passes the gradient through.
- **Documentation**
  - Remark 4: `float32` errors for small faults far from the stations, and the known limitation of the gradients for nearly vertical faults.
  - The `float32` warning now mentions small faults.
- **Added tests** for the gradients at stations on the extension of a fault edge, and for the gradients of nearly vertical faults.

## 0.2.0

First working release, debugged and refactored together with `OkadaTorch` 0.2.0. Earlier development versions did not work properly.

- **Fixes specific to JAX**
  - `lax.cond` was handed functions defined anew on every call, so every call outside `jax.jit` compiled again and leaked the compiled code until the process ran out of memory mappings. Both formulae are now evaluated and one is selected with `jnp.where`.
  - `D / (ET2 + Q2)` returned `NaN` where the original FORTRAN is finite (a guard that used to hide the `0/0` had been removed).
- **Gradient issues** 
  - Removed the remaining `if DISLn != 0.0` / `if POTn != 0.0` from the Okada (1992) kernels. They dropped the gradient at `rake=0` or `slip=0`, and made those kernels impossible to `jax.jit` or `jax.vmap`.
  - Fixed `NaN` gradients caused by `jnp.where`, whose unselected branch is still evaluated: denominators are now made safe before the division.
  - Fixed incorrect gradients `d/d(dip)` near and at `dip = 90`, using a surrogate gradient from the inclined-fault formula evaluated at `dip ≈ 90`.
- **Singular station treatment** 
  - At singular stations, the output is exactly zero, and `compute(..., return_iret=True)` reports which ones they are. Dummy coordinates are assigned to those stations so that the gradients stay finite.
- **New features**
  - `params["opening"]` (tensile) and `params["inflation"]` (isotropic; point source with `z` only) are now supported in `OkadaWrapper`.
  - `jax.vmap` over every source parameter is supported.
- **Input validation** 
  - Raises `ValueError` instead of `AssertionError`.
  - Unrecognized keys are rejected rather than ignored.
  - Inputs are cast to one floating dtype, and Python numbers and numpy arrays are placed on the device of the other inputs.
  - A warning is displayed in `float32`.
- **Units** 
  - Tolerances are relative, so the same fault gives the same answer whether you work in meters or kilometers.
- **Added tests**, including a comparison with the original FORTRAN output and with `OkadaTorch`.
