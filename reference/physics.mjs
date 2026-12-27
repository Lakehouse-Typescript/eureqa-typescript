import assert from "node:assert/strict";
import {
  discoverInvariant,
  scoreInvariant,
  symbolicRegression,
} from "eureqa-typescript";

// Independently evaluate the equations of motion at varied states, including large angles.
function doublePendulum(start, count) {
  const a = [],
    b = [],
    u = [],
    v = [],
    du = [],
    dv = [];
  for (let i = start; i < start + count; i++) {
    const x = 2.2 * Math.sin(i * 3.57),
      y = 2.3 * Math.cos(i * 2.48);
    const w = 4 * Math.sin(i * 3.07),
      z = 4 * Math.cos(i * 1.783);
    const c = Math.cos(x - y),
      s = Math.sin(x - y);
    const r1 = -19.62 * Math.sin(x) - z * z * s,
      r2 = w * w * s - 9.81 * Math.sin(y);
    a.push(x);
    b.push(y);
    u.push(w);
    v.push(z);
    du.push((r1 - c * r2) / (2 - c * c));
    dv.push((2 * r2 - c * r1) / (2 - c * c));
  }
  return { inputs: { a, b, u, v }, derivatives: { a: u, b: v, u: du, v: dv } };
}

const train = doublePendulum(1, 500),
  test = doublePendulum(1001, 300);
const result = discoverInvariant(train.inputs, {
  derivatives: train.derivatives,
});
const metrics = scoreInvariant(result.best.expression, test.inputs, test);
console.log("Double pendulum", result.best.equation);
console.log(
  "Unseen slope error",
  metrics.error,
  "relative drift",
  metrics.relativeDrift,
);
assert.ok(metrics.error < 1e-8 && metrics.relativeDrift < 1e-10);

const theta = train.inputs.a,
  omega = train.inputs.u;
const acceleration = theta.map((x) => -9.81 * Math.sin(x));
const force = symbolicRegression({ theta, omega }, acceleration);
const energy = discoverInvariant(
  { theta, omega },
  { derivatives: { theta: omega, omega: acceleration } },
);
console.log("Pendulum acceleration", force.best.equation);
console.log("Pendulum energy", energy.best.equation);
assert.ok(force.best.error < 1e-10 && energy.best.error < 1e-10);
