# nydsge

**Native Python implementation of covered New York Fed Model1002 workflows,
with no Julia runtime dependency.**

`nydsge` constructs, solves, filters, estimates and forecasts public
[`FRBNY-DSGE/DSGE.jl`](https://github.com/FRBNY-DSGE/DSGE.jl) specifications on a
NumPy/SciPy float64 CPU reference path. This is an independent implementation,
not a Federal Reserve product or institutional certification. The source model
is from the **Federal Reserve Bank of New York**, not the Board's FRB/US model.

Julia is optional offline development tooling for regenerating oracle fixtures.
Normal computation does not invoke Julia or read oracle results. Python-only
CI checks the committed fixtures; it does not regenerate the independent oracle.

## Current status

The original `ss10` hard target (vintage `181115`, forecast start `2018-Q4`,
40 quarters and 1,000 shared shock draws) passes the documented mixed
`atol=rtol=1e-10` comparison. The public 29-regime `ss104` specification has
separate matrix, likelihood, smoother and forecast gates. Its controlled replay
and three parameter perturbation fixtures pass their original scoped gates;
independent-machine exceptions remain disclosed. **There is no blanket
`1e-10` claim for ss104 or for newly added features.**

Use the [feature and tolerance matrix](docs/feature_matrix.md) to distinguish
Julia-parity coverage, native invariant tests and incomplete validation.
The [daily-driver workflow](docs/daily_driver.md) gives clean-environment checks
and reproducible analysis guidance. See also the
[release fixture recipe](docs/release_fixture.md),
[ss104 milestone evidence](docs/ss104_m6.md), and
[per-area port inventory](docs/port_matrix.csv).

Public-default forecasts are illustrative conditional model results. The M7
estimated mode remains **EXPERIMENTAL** and unconverged; it is not a validated posterior. Matching
public source code does not imply matching the NY Fed's private production
parameters, inputs, conditioning or published forecast. Empirical forecast
accuracy needs a separate real-time out-of-sample evaluation, which is not yet
provided. Historical OIS, survey and anticipated-GDP data gaps remain explicit.

- **Port correctness: MET** for the documented covered public-model contracts;
  scope-specific tolerances and cross-machine exceptions remain in the matrix.
- **Estimated-forecast readiness: NOT MET** for the unconverged M7 candidate.

Accelerator certification remains platform-specific; NumPy CPU is the reference.

## Installation

```powershell
uv sync --locked        # core package (NumPy/SciPy CPU reference path)
uv sync --locked --extra plot # + matplotlib for forecast report figures
uv sync --extra torch   # + Torch backend (use a CUDA/MPS wheel for acceleration)
uv sync --extra jax     # + JAX backend (CPU, or Linux CUDA)
```

`nydsge` requires Python ≥ 3.12. For Windows CUDA, install a Torch CUDA wheel
matching your toolkit before relying on `--backend torch --device cuda`.

Confirm the environment:

```powershell
uv run nydsge doctor --json      # platform, backend, device, dtype availability
uv run nydsge vv runtime-purity  # asserts no Julia/WSL/shell-out in the runtime
```

## Quickstart (CLI)

```powershell
# Discover models and solve the state-space system.
uv run nydsge models --json
uv run nydsge solve

# Forecast 40 quarters (modal path) and summarize with means/bands.
uv run nydsge forecast --horizon 40
uv run nydsge meansbands --input-type full --draws 1000 --seed 123 --horizon 40

# Produce a full forecast analysis report (panel + IRFs + decomposition).
uv run nydsge report forecast --data path\to\observables.csv --horizon 40 --output-dir outputs\forecast_report
```

## Documentation

- [Technical and command reference](docs/README-reference.md): complete Python API, architecture, data, estimation, forecast and validation commands retained from the former README.
- [Feature and tolerance matrix](docs/feature_matrix.md): scoped gates and unresolved exceptions.
- [Offline daily-driver workflow](docs/daily_driver.md) and [release fixtures](docs/release_fixture.md).
- [Ad hoc analytics tools](general_analytics_tools/README.md): fixed-parameter policy surprises and diagnostics.
- [Port inventory](docs/port_matrix.csv) and [porting plan](PORTING_PLAN.md).

## Development

[Contributing](CONTRIBUTING.md) · [CPU checks](.github/workflows/python-cpu.yml) · [Security](SECURITY.md)

```powershell
uv sync --locked --extra plot
uv run ruff format --check .
uv run ruff check .
uv run ty check .
uv run nydsge vv runtime-purity
uv run pytest
```

Hosted CPU checks use committed fixtures and a small offline smoke. These are port and implementation checks, not a forecast endorsement.

## License and attribution

[BSD 3-Clause](LICENSE), retaining upstream copyright and attribution to [DSGE.jl](https://github.com/FRBNY-DSGE/DSGE.jl). No affiliation or endorsement by the New York Fed is implied.
