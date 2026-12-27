import assert from "node:assert/strict";
import {
  binary,
  constant,
  fitConstants,
  formatExpression,
  predict,
  regressionMetrics,
  unary,
  variable,
} from "eureqa-typescript";

// D. Misra (1978), NIST Statistical Reference Datasets, Misra1a.
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat
const x = [
  77.6, 114.9, 141.1, 190.8, 239.9, 289, 332.8, 378.4, 434.8, 477.3, 536.8,
  593.1, 689.1, 760,
];
const y = [
  10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01,
  66.4, 75.47, 81.78,
];
for (const [a, b] of [
  [500, 0.0001],
  [250, 0.0005],
]) {
  const exponent = binary("*", constant(-b), variable("x"));
  const initial = binary(
    "*",
    constant(a),
    binary("-", constant(1), unary("exp", exponent)),
  );
  const fit = fitConstants(initial, { x }, y, {
    parameters: [0, 2],
    iterations: 100,
  });
  const rss = regressionMetrics(y, predict(fit, { x })).rmse ** 2 * x.length;
  console.log(formatExpression(fit, 12), "residual sum of squares", rss);
  assert.ok(Math.abs(rss - 0.12455138894) < 1e-10);
  assert.ok(Math.abs(fit.left.value - 238.94212918) < 1e-5);
  assert.ok(
    Math.abs(fit.right.right.arg.left.value + 0.00055015643181) < 1e-10,
  );
}
