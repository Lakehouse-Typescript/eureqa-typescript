# Reference checks

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [CLI](../README.md#command-line) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

Run these checks from the source checkout. The physics and NIST checks are self-contained. The MuJoCo check also uses a local simulator.

## Driven pendulum

Place the built `mujoco-typescript` checkout next to `eureqa-typescript`, with `dist/index.js` and `examples/pendulum.xml` available. Run `npm run reference:mujoco`. The [script](mujoco.mjs) regenerates the observations in memory, checks them against the [fixture](../examples/pendulum.csv), learns the acceleration law and tests it on new trajectories. To refresh the fixture after a simulator change, run `node reference/mujoco.mjs --write` after building.

Training starts from the model's release keyframe at 1.15 rad and zero speed. The motor command is `0.47 sin(2.5 t) + 0.31 cos(4.1 t)`. The simulator holds each midpoint command over a 0.002 s integration step. The fixture records the nominal drive at each sample time along with angle and speed every 0.01 s. The 801 samples include both endpoints of the eight-second run.

A local fifth-degree polynomial over nine samples estimates angular acceleration. The search receives angle, velocity, torque and this estimate. It selects a formula with training RMSE of about 8.03 × 10⁻⁷ rad/s² at an absolute tolerance of 5 × 10⁻⁵ rad/s².

Each test starts the simulator and the learned model at the same state. A separate fourth-order Runge–Kutta integrator advances the learned model using its own predicted state and the shared motor command. Angular RMSE is the square root of the mean squared difference in unwrapped angles over 5,000 steps, converted to degrees.

| Test | Initial angle (rad) | Initial speed (rad/s) | Torque | 10 s angular RMSE |
| --- | ---: | ---: | --- | ---: |
| Changed drive | 0.75 | 0 | 0.65 cos(1.73 t) − 0.35 sin(3.25 t) | 0.000070538° |
| Free oscillation | −1.3 | 0 | 0 | 0.0000025890° |
| Initial velocity | 0 | 2.7 | 0 | 0.0000023044° |

These results describe the included simulation protocol and its measurement precision. The packaged demo uses the stored observations and runs independently of the simulator.

## Pendulum energy

Run `npm run reference:physics`. The [physics script](physics.mjs) evaluates ideal equations of motion at varied states with exact rates. It uses the law families in [Schmidt and Lipson, Science 324 (2009)](https://doi.org/10.1126/science.1165893) as benchmarks on independently generated data.

For a single pendulum the search finds `−9.81 sin(θ)` for acceleration and a quantity proportional to `ω² − 19.62 cos(θ)` for energy. For the double pendulum each point mass and length is one in SI units. The angles `a` and `b` are absolute and `u` and `v` are their respective rates. The simulator solves the coupled mass matrix at each state. The search uses 500 state and rate vectors, starting with the default operators.

```text
E = u v cos(a − b) + u² − 19.62 cos(a) + 0.5 v² − 9.81 cos(b)
```

On 300 additional states the discovered expression has a worst-pair slope error of about 5.4 × 10⁻¹⁴ and relative drift of about 6.3 × 10⁻¹⁶. These diagnostics measure instantaneous conservation. The driven pendulum check above measures trajectory prediction over time.

## Published nonlinear fit

Run `npm run reference:nist`. The [coefficient check](nist.mjs) uses the 14 measured pressure and volume pairs, the exponential model, and both starting points from [NIST's Misra1a dataset](https://www.itl.nist.gov/div898/strd/nls/data/misra1a.shtml). It holds the literal one fixed and optimizes the two parameters in `a (1 − exp(−b x))`. This isolates parameter fitting from the structure search.

| Quantity | [NIST certified result](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat) | Absolute tolerance |
| --- | ---: | ---: |
| a | 238.94212918 | 10⁻⁵ |
| b | 0.00055015643181 | 10⁻¹⁰ |
| Residual sum of squares | 0.12455138894 | 10⁻¹⁰ |

Both starting points converge within these tolerances.
