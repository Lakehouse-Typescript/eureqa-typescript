# Working with measurements

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

[Choose a question](#choose-a-question) · [Fit a rate](#fit-a-rate) · [Discover an invariant](#discover-an-invariant) · [How the search works](#how-the-search-works) · [Use a discovered formula](#use-a-discovered-formula)

## Choose a question

| Question | Entry point | Reported error |
| --- | --- | --- |
| Which formula predicts a measured target? | `symbolicRegression(inputs, target, options)` | Root mean squared error, in target units |
| Which equation predicts a rate? | `differentiate(time, signal)` followed by `symbolicRegression` | Root mean squared error, in rate units |
| How do several signals change together? | `differentiateColumns(time, signals, options)` | One rate column per signal, with the original names |
| Which combination of state variables stays constant? | `discoverInvariant(inputs, options)` | Worst mean logarithmic slope error over ordered coordinate pairs |
| How well does a known formula fit? | `fitConstants(expression, inputs, target, options)` and `regressionMetrics` | RMSE, mean absolute error and R² |

The core operates on named columns of finite real numbers. Use arrays, typed arrays or numeric array-like values of equal length. Variable names start with a letter or underscore and can include digits. The trigonometric functions use radians. Choose consistent units for each experiment.

`parseTable(text)` reads a header followed by numeric rows separated by commas, tabs or whitespace. It supports decimal and scientific notation and simple quoted fields. It returns an object with one `Float64Array` per column. Each column needs a unique identifier.

## Fit a rate

```js
import { differentiate, symbolicRegression } from "eureqa-typescript";

function fitAcceleration({ time, theta, omega, torque }, validation) {
  const alpha = differentiate(time, omega, { window: 9, degree: 5 });
  return symbolicRegression({ theta, omega, torque }, alpha, {
    validation, // { inputs: { theta, omega, torque }, target: alpha } from a separate run
    seed: 42,
    tolerance: 5e-5,
    onProgress({ generation, bestTrainingError }) {
      console.log(generation, bestTrainingError);
    }
  });
}
```

`differentiate(time, values, options)` fits a polynomial centered at each sample. It uses a nearest-neighbor window, tricube weights and a QR solve on scaled time offsets. Near each endpoint the window shifts toward the available observations. Time can be irregular and must increase inside each trial.

| Option | Default | Meaning |
| --- | --- | --- |
| `trial` | One trajectory | Numeric trial IDs. A change starts a new contiguous trajectory and allows time to restart. |
| `window` | Up to 9 | Number of neighbors including the sample, from 2 to the shortest trial length |
| `degree` | Up to 3 | Degree from 1 to 8, smaller than the window and at least the derivative order |
| `order` | 1 | Use 0 for smoothing, 1 for first derivatives and 2 for second derivatives. Orders up to the polynomial degree are supported. |

Larger windows smooth more strongly. Compare several widths on independent trajectories when the data contains noise. Compute derivatives for training and validation separately.

### Compare simulated and estimated velocity

Pass the position and velocity columns from a MuJoCo rollout directly to `differentiateColumns`. Each signal has one value per timestamp. For a sliding joint measured in metres and seconds, `rates.qpos0` estimates velocity in m/s and `rates.qvel0` estimates acceleration in m/s².

```js
import { differentiateColumns, regressionMetrics } from "eureqa-typescript";

function inspectSlide({ time, qpos0, qvel0 }) {
  const rates = differentiateColumns(time, { qpos0, qvel0 });
  return {
    velocityError: regressionMetrics(qvel0, rates.qpos0).rmse,
    acceleration: rates.qvel0,
  };
}
```

The options match `differentiate`. Each output is a fresh `Float64Array`. Signals share the local QR factorization, and consecutive windows with identical time offsets reuse it. Each trial starts a fresh fit. The same calculation supplies rates to `discoverInvariant` and `scoreInvariant` when you pass timestamps.

## Discover an invariant

Use `discoverInvariant({ x, v }, { time })` to estimate rates or `discoverInvariant({ x, v }, { derivatives: { x: v, v: acceleration } })` to supply them directly. With `time`, pass `smoothing: { trial, window, degree }` for local fitting. A validation set has `inputs` plus its own `time` and smoothing settings or its own `derivatives`.

Select the state variables that the desired law should relate. The score requires a measurable contribution from every selected coordinate. For a pendulum, use angle and angular velocity to look for a conserved energy. To describe a driven or damped system, try fitting acceleration as a function of the state and drive instead.

For a candidate `F`, automatic differentiation gives each partial derivative `Fᵢ`. Let `rᵢ` denote the measured time derivative of variable `i`. A conserved quantity has total derivative `D = Σ Fᵢ rᵢ = 0`. The following diagnostics are available through `scoreInvariant(expression, inputs, rates)`.

- `error` compares the measured slope for each ordered pair `(i, j)` with the slope implied by `D = 0`. The absolute discrepancy is `|D / (Fᵢ rⱼ)|`. Average `log(1 + discrepancy)` over usable samples, then take the largest pair average. In higher dimensions this calculation follows the observed rates of the remaining coordinates.
- `relativeDrift` is the Euclidean norm of `D` across samples divided by the root sum of squares of all individual contributions `Fᵢ rᵢ`. It measures instantaneous drift relative to the motion.

Each pair needs a finite, nonzero denominator on at least half the samples. A constant, a canceled variable or a formula below the usable motion threshold receives infinite error. Both diagnostics are unchanged when the whole expression is multiplied by a nonzero constant. A low score identifies a candidate for further experiments. Test it at other amplitudes, frequencies and initial conditions.

## How the search works

The design follows the equation search, derivative comparisons and accuracy–complexity tradeoff in [Schmidt and Lipson (2009)](https://doi.org/10.1126/science.1165893). This implementation uses its own expression grammar, numerical solvers and selection rules.

1. Start with variables, optional seed trees and small combinations of the allowed operators. Explore larger expressions by subtree mutation and crossover, retaining terms that contributed to accurate models as well as a reserve of simple terms.
2. Fit weighted sums of terms by forward selection and reorthogonalized QR. For explicit regression, damped Gauss–Newton steps refine constants in promising structures. This can adjust a frequency or phase inside a trigonometric function.
3. For invariants, fix one term's coefficient to one and fit the remaining time derivatives to cancel its derivative. A second pass projects onto simple terms jointly and refits a sparse subset. Rank resulting formulas by their slope errors.
4. Keep the lowest training error for each node count. Once the search ends, score those finalists on validation observations when supplied. Keep every increase in complexity that strictly reduces the selected error. This is the returned Pareto frontier.

### Search controls

| Option | Default | Meaning |
| --- | --- | --- |
| `unary` | `square, sin, cos` | Also available are `cube, exp, log, sqrt, abs, tanh` |
| `binary` | `*, /, +, -` | Operators inside generated terms. The outer model fits a weighted sum. |
| `seeds` | Empty | Additional expression trees supplied as starting terms |
| `seed` | 42 | Unsigned 32-bit seed for reproducible variations |
| `populationSize` | 128 | Budget for fresh, distinct terms per round |
| `generations` | 12 | Evolutionary rounds after initial generation zero |
| `maxTerms` | 5 | Maximum terms in the outer sum, including the anchor for invariants |
| `maxComplexity` | 35 | Maximum node count including operators, variables and constants |
| `tolerance` | 0 | Absolute error threshold for training and model selection |
| `onProgress` | Optional | Receives the generation, evaluation count, best training error and complexity. Return `false` to finish the search. |
| `intercept` | `true` | Explicit regression can include a fitted offset. |
| `refine` | `true` | Explicit regression tunes nonlinear parameters in promising models. |

Use `unary: [], binary: []` to fit a weighted sum of raw variables. Seed trees can supply additional building blocks such as a term learned on a simpler system. Larger budgets explore more combinations. Repeating the search with different seeds and fresh data helps assess how reliably a law appears.

### Interpret the result

Both searches return `best`, `frontier`, `evaluations`, `generations`, `trainingRows` and `validationRows`. An evaluation is a training score calculation for a complete expression within the size budget. An expression can be evaluated more than once during fitting.

Each candidate contains a full-precision `expression`, a display `equation`, `complexity`, `trainError` and `error`. The last field uses validation data when supplied and training data otherwise. The frontier runs from simplest to most accurate. The selected candidate is the simplest within 1% of the minimum error plus numerical roundoff, or within the requested absolute tolerance, whichever allows a larger error. Training stops after a round that reaches the tolerance or numerical floor.

## Use a discovered formula

```js
import { compile, formatExpression, gradient, readExpression } from "eureqa-typescript";

function reload(json, observation) {
  const tree = readExpression(JSON.parse(json).best.expression);
  const model = compile(tree);
  return {
    formula: formatExpression(tree, 12),
    value: model(observation),
    partials: gradient(tree, observation)
  };
}
```

Save a result with `JSON.stringify(result)`. `readExpression` validates and copies a JSON tree. `compile` builds a reusable function for individual rows. `evaluate(expression, row)` handles a single observation and `predict(expression, columns)` returns a `Float64Array`. The evaluators use arithmetic and math functions directly. They report missing variables, nonfinite values and real-domain errors.

Build expressions with `variable(name)`, `constant(value)`, `unary(op, arg)` and `binary(op, left, right)`. Inspect a tree with `variables`, `complexity` and `formatExpression`. To recalibrate a known formula, call `fitConstants(tree, inputs, target, { iterations: 30 })`. By default it tunes every numeric literal. Use `parameters: [0, 2]` to fit just the first and third literals in left-to-right order, as shown in the [NIST check](reference/nist.mjs).
