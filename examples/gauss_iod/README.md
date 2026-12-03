# Gauss IOD, GRSS orbit fitting, and JPL comparison

This example initializes an orbit with `grss.fit.fit_iod.gauss_iod`, fits
additional angular observations with the repository's actual
`FitSimulation.filter_lsq`, and propagates the fitted state with native GRSS.
Later JPL Horizons vectors provide a held-out position comparison.

The examples cover Eros, Ceres, Pallas, and Vesta. They use ideal Earth-center
geometric directions derived from the cached JPL vectors, with no added noise.
They are controlled recovery tests, not validation against independent telescope
measurements or an estimate of real-world accuracy.

## View the saved comparison

From the repository root:

```sh
python -m pip install -r examples/gauss_iod/requirements.txt
python examples/gauss_iod/compare_arcs.py
```

This opens a standard Matplotlib window using the committed sample results.
It needs no native extension, kernels, or network access. Add `--save-only`
to export PNG/PDF without opening a window. Generated files go under `results/`,
which is ignored by Git.

![31-day versus 61-day fits](sample_results/longer_arc_comparison.png)

## Run the actual fits

First build the GRSS native extension for the Python interpreter being used,
following the repository's build instructions. The loader searches `grss/`
and `build/` for that interpreter's `libgrss` extension. If it is elsewhere,
set `GRSS_NATIVE_PATH` to the full extension filename. This example loads
the real extension and fitting source directly, avoiding package startup's
automatic downloads of unrelated data.

The DE440 run requires the following kernels in `grss/kernels/`, or a directory
specified by `GRSS_KERNEL_PATH`:

| Local filename | Source |
|---|---|
| `de440.bsp` | [NASA NAIF planetary kernels](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/) |
| `sb441-n16s.bsp` | [JPL short-term asteroid kernel](https://ssd.jpl.nasa.gov/ftp/xfr/sb441-n16s.bsp) |
| `earth_historic.bpc` | NAIF `earth_620120_260806.bpc` |
| `earth_latest.bpc` | NAIF `earth_latest_high_prec.bpc` |
| `earth_predict.bpc` | NAIF `earth_2026_260806_2126_predict.bpc` |
| `moon_pa_de440.bpc` | NAIF `moon_pa_de440_200625.bpc` |

The orientation files are in [NASA NAIF's PCK directory](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/)
or its `a_old_versions/` archive. They are mapped by the native integrator
even though this geometric-angle experiment does not need a surface observer.
Kernels and compiled binaries are not committed here.

```sh
# Three input sightings (Jan 1, 5, 10) initialize Gauss; Jan 15 selects a candidate.
# Fit 31 daily directions through Jan 31; score Feb 1–Jul 9.
python examples/gauss_iod/fit.py --save-only

# Same Gauss initialization, now fit 61 directions through Mar 2.
python examples/gauss_iod/fit.py --fit-days 61 --save-only

# Compare the newly computed fits only on their COMMON held-out Mar 3–Jul 9 dates.
python examples/gauss_iod/compare_arcs.py \
  --results-root examples/gauss_iod/results

# Check observation derivatives against finite differences and check data isolation.
python examples/gauss_iod/validate_fit.py
```

Omit `--save-only` to open the before/after error plot, fitted errors in metres,
trajectory overview, and close-up. `--output`, `--objects`, and `--tol` support
isolated runs and numerical checks; see `fit.py --help`.

## What is fitted

Only six Cartesian initial-state components are fitted. The initial guess is
the Gauss state translated from heliocentric to barycentric coordinates by
adding the Sun's position **and velocity** at the middle observation epoch.
Output states are translated back at each matching TDB evaluation time.
Frames are ICRF equatorial; distances are AU and time is days/MJD TDB.

The fitting table contains RA/Dec and uniformly nominal 1-arcsec weights.
No later target position/velocity is supplied to the fit. A geometric-angle
adapter predicts matching geometric RA/Dec and composes their derivatives
with native GRSS state-transition matrices. The normal `filter_lsq`, weighting,
and state-correction methods are inherited unchanged. This adapter is necessary
because GRSS's regular optical observation model applies apparent-position
corrections, whereas these reference inputs are geometric.

The adapter supplies only the Earth-center station metadata needed here. It
also removes Ceres/Pallas/Vesta from their own perturbing-body list and disables
encounter logging between massless alternative trajectories. Gravitational
force terms remain enabled. Four corrections are allowed before GRSS's normal
convergence test to avoid premature stopping with noise-free data and nominal
weights. The fit does not use a prior constraining the answer to JPL.

## Interpreting the results

The original Jan 10–Jul 9 figure spans 180 days after the last **Gauss** input.
It is not a 180-day forecast after the last **fitting** observation: the 31-day
fit has 159 held-out daily epochs, while the 61-day fit has 129. The arc comparison
uses only the latter interval, outside both fits.

Representative July 9 errors from the committed sample runs:

| Object | Gauss + GRSS before fitting | After 31-day fit | After 61-day fit |
|---|---:|---:|---:|
| Eros | 170,821 km | roughly 90–115 m | roughly 25–30 m |
| Ceres | 13,962 km | about 69 m | about 62 m |
| Pallas | 30,060 km | about 12 m | about 10 m |
| Vesta | 97,274 km | about 8 m | about 10 m |

The largest gain is from fitting additional observations after Gauss provides
the seed. Extending the fitting arc helps Eros clearly but does not improve all
four cases. This is additional information, not a change to classical Gauss IOD.
Numerical sensitivity matters at the remaining scale: tightening integration
tolerance changes Eros by about 25 m in the 31-day fit and 5 m in the 61-day fit.
Do not treat printed decimal metres as significant or as an uncertainty bound.
The exact-start GRSS controls differ from JPL by about 7–48 m at the endpoint.

`sample_results/` contains the reported Cartesian comparisons, angular fit
inputs, fitted states, iteration histories, and figures. The exact source
requests and Horizons response metadata are retained in `data/`. Sources are
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) and its
[API conventions](https://ssd-api.jpl.nasa.gov/doc/horizons.html).

## Validation

```sh
python -m unittest discover -s tests/python/iod -v
python -m unittest discover -s tests/python/iod_benchmark -v
```

The first suite checks Gauss against independent analytic orbits. The second
checks cached epochs/frames, angular inputs, held-out data isolation, and the
saved errors against full 3D Cartesian separations, without pretending to run
native GRSS. Actual native fitting and derivative checks are separate commands
above; they require the compiled extension and kernels.
