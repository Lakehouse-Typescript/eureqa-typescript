# eureqa-typescript

Discover equations of motion and conserved quantities from numeric observations in Node.js and browsers. The library searches mathematical expressions, fits their constants and returns a set of formulas that trade accuracy for simplicity.

[API guide](FEATURES.md) · [Pendulum example](examples/pendulum.mjs) · [Conservation laws](examples/invariants.mjs) · [Reference checks](reference/README.md) · [Apache 2.0](LICENSE)

## Discover a pendulum's equation of motion

From the package root, use Node.js 20 or newer.

```sh
npm ci
npm run demo
```

The [sample data](examples/pendulum.csv) contains eight seconds of angle, angular velocity and motor torque from a driven pendulum. The example estimates acceleration from the velocity measurements and searches for a formula. The selected model has 12 expression nodes.

```text
dω/dt = 2.5026369 × torque − 13.073316 × sin(θ) − 0.15015795 × ω
```

The model predicted three new 10-second simulations with angular RMSE below 0.000071° each. The [experiment notes](reference/README.md) give the driving forces, starting conditions and error metric.

To try the same workflow with a file of your own, start with the [table reader](#load-a-table-of-measurements)
and choose the measured column you want to predict.

## Fit your own measurements

Provide one numeric array per variable. Entries at the same index belong to the same observation.
You can pass `Float64Array` columns from [`parseTable`](#load-a-table-of-measurements) directly to
`symbolicRegression`. Keep `best.expression` for predictions and use `best.equation` for display.

```js
import { symbolicRegression, predict } from "eureqa-typescript";

const x = Array.from({ length: 101 }, (_, i) => (i - 50) / 10);
const y = x.map(value => 2 * value ** 2 + 3);
const result = symbolicRegression({ x }, y);

console.log(result.best.equation); // 2 * x^2 + 3
console.log(predict(result.best.expression, { x: [6, 7] })); // Float64Array [75, 101]
console.table(result.frontier.map(({ equation, complexity, error }) =>
  ({ equation, complexity, error })
));
```

For measured targets, pass a separate experiment with `validation: { inputs, target }`. The search uses training observations to evolve the expressions and fit coefficients. It then uses validation error to rank the finalists. Reserve another trajectory for a final prediction check.

Use `regressionMetrics(actual, predicted)` to compare two equal-length arrays
of finite observations. It returns `rmse` and `mae` in the original units
and `r2` relative to the mean of the observations. Typed arrays work directly.

## Load a table of measurements

Use `parseTable` for comma-separated, tab-separated or space-aligned readings. The header names the variables and each column becomes a `Float64Array`. For example, three equally spaced positions give a constant speed of 2 units per second.

```js
import { parseTable, differentiate } from "eureqa-typescript";

const { seconds, position } = parseTable(`
  seconds   position
     0         1
     1         3
     2         5
`);
const speed = differentiate(seconds, position);
console.log(Array.from(speed, v => v.toFixed(2))); // ["2.00", "2.00", "2.00"]
```

## Find a conserved quantity

Run `npm run demo:invariants`. The example uses positions and velocities from an oscillator to find a function that stays constant along each trajectory. It estimates rates from timestamps. You can also supply rates directly.

```js
import { discoverInvariant, scoreInvariant } from "eureqa-typescript";

const t = Array.from({ length: 300 }, (_, i) => i * 0.01);
const x = t.map(s => Math.cos(2 * s));
const v = t.map(s => -2 * Math.sin(2 * s));
const derivatives = { x: v, v: x.map(q => -4 * q) };
const { best } = discoverInvariant({ x, v }, { derivatives });
console.log(best.equation);
console.log(scoreInvariant(best.expression, { x, v }, { derivatives }));
```

Here `x² + 0.25 v²` and `4 x² + v²` describe the same conserved quantity up to scale. The score measures how well a candidate predicts the slopes of the observed motion.

## Use the command line

Run `npm run build` first. This example saves the full search result and uses its selected equation to predict acceleration on two new rows.

```sh
node dist/cli.js fit examples/pendulum.csv \
  --inputs theta,omega,torque --derivative omega --time time \
  --degree 5 --tolerance 0.00005 --json > model.json

printf 'theta,omega,torque\n0,0,1\n0,1,0\n' | \
  node dist/cli.js predict - --model model.json
```

Use `--target y` to fit a measured column, or `invariant` to discover a conserved quantity. Run `node dist/cli.js --help` for the full command list.

## Install a local build

Run `npm pack` here and `npm install /path/to/eureqa-typescript-0.1.0.tgz` in the consuming project. The archive includes ES modules, TypeScript declarations, examples and the `eureqa-ts` command. The library has zero runtime dependencies. Browsers can import the root package through a bundler or load `dist/index.js` as an ES module. Use a Web Worker for long searches.

## Development

```sh
npm run typecheck
npm test
npm run reference:physics
npm run reference:nist
```

The [reference guide](reference/README.md) also covers the optional MuJoCo checkout, fixture generation and the three held-out rollouts.

## Research background

This independent implementation draws on Michael Schmidt and Hod Lipson's [Distilling Free-Form Natural Laws from Experimental Data](https://doi.org/10.1126/science.1165893) and the [Creative Machines Lab's Eureqa project](https://www.creativemachineslab.com/eureqa.html). It combines evolutionary symbolic regression with sparse least-squares fitting, automatic differentiation and a derivative-pair score for conservation laws. The [method guide](FEATURES.md#how-the-search-works) describes the algorithm implemented here.
