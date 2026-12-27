import test from "node:test";
import assert from "node:assert/strict";
import {
  binary,
  constant,
  discoverInvariant,
  predict,
  scoreInvariant,
  unary,
  variable,
} from "eureqa-typescript";

const time = Array.from({ length: 261 }, (_, i) => i * 0.013);
function orbit(amplitude, phase) {
  const x = time.map((t) => amplitude * Math.cos(2 * t + phase)),
    v = time.map((t) => -2 * amplitude * Math.sin(2 * t + phase));
  return { inputs: { x, v }, derivatives: { x: v, v: x.map((x) => -4 * x) } };
}
const train = orbit(1, 0.4),
  valid = orbit(1.85, 0.17);
const x = variable("x"),
  v = variable("v");

test("discovers oscillator energy and generalizes to a new orbit", () => {
  const { best } = discoverInvariant(train.inputs, {
    derivatives: train.derivatives,
    validation: valid,
  });
  assert.ok(best.error < 1e-10);
  assert.ok(best.complexity <= 7);
  const levels = [];
  for (const data of [train, valid]) {
    const values = predict(best.expression, data.inputs);
    assert.ok(Math.max(...values) - Math.min(...values) < 1e-10);
    levels.push(values[0]);
    assert.ok(
      scoreInvariant(best.expression, data.inputs, data).relativeDrift < 1e-12,
    );
  }
  assert.ok(Math.abs(levels[1] / levels[0] - 1.85 ** 2) < 1e-10);
});

test("estimates rates independently for training and validation trajectories", () => {
  const smoothing = { degree: 5 };
  const { best } = discoverInvariant(train.inputs, {
    time,
    smoothing,
    tolerance: 1e-4,
    validation: { inputs: valid.inputs, time, smoothing },
  });
  assert.ok(best.error < 1e-4);
  assert.ok(best.complexity <= 7);
  assert.ok(
    scoreInvariant(best.expression, valid.inputs, valid).relativeDrift < 1e-7,
  );
});

test("a nonlinear pendulum yields the cosine potential", () => {
  const angle = time.map((t) => 2.4 * Math.sin(t * 16)),
    speed = time.map((t) => 3 * Math.cos(t * 1.7));
  const derivatives = {
    angle: speed,
    speed: angle.map((x) => -9.81 * Math.sin(x)),
  };
  const result = discoverInvariant({ angle, speed }, { derivatives });
  assert.match(result.best.equation, /cos\(angle\)/);
  assert.ok(result.best.error < 1e-9);
  const values = predict(result.best.expression, { angle, speed });
  const expected = angle.map((x, i) => speed[i] ** 2 - 19.62 * Math.cos(x));
  assert.ok(
    values.every(
      (v, i) => Math.abs(v - (expected[i] * values[0]) / expected[0]) < 1e-9,
    ),
  );
});

test("a three-coordinate sphere is recovered from tangent vectors", () => {
  const x = time.map((t) => Math.cos(2 * t) * Math.cos(3 * t));
  const y = time.map((t) => Math.cos(2 * t) * Math.sin(3 * t));
  const z = time.map((t) => Math.sin(2 * t));
  const derivatives = {
    x: time.map((t, i) => -3 * y[i] - 2 * z[i] * Math.cos(3 * t)),
    y: time.map((t, i) => 3 * x[i] - 2 * z[i] * Math.sin(3 * t)),
    z: time.map((t) => 2 * Math.cos(2 * t)),
  };
  const result = discoverInvariant({ x, y, z }, { derivatives });
  const values = predict(result.best.expression, { x, y, z });
  assert.ok(result.best.error < 1e-8);
  assert.ok(values.every((v) => Math.abs(v - 1) < 1e-10));
});

test("slope score penalizes the wrong sign and rejects trivial expressions", () => {
  const energy = binary(
    "+",
    unary("square", v),
    binary("*", constant(4), unary("square", x)),
  );
  const wrong = { ...energy, op: "-" };
  assert.ok(scoreInvariant(wrong, train.inputs, train).error > 0.1);
  for (const expr of [
    constant(0),
    x,
    binary("+", x, binary("-", v, v)),
    binary("-", energy, energy),
  ]) {
    assert.equal(scoreInvariant(expr, train.inputs, train).error, Infinity);
  }
  const zeroCrossing = {
    inputs: { x: [1, 0, 0.6, 0.8], v: [0, -2, -1.6, -1.2] },
    derivatives: { x: [0, -2, -1.6, -1.2], v: [-4, 0, -2.4, -3.2] },
  };
  assert.equal(
    scoreInvariant(energy, zeroCrossing.inputs, zeroCrossing).error,
    0,
  );
});

test("invariant discovery validates each trajectory and reports exhausted searches", () => {
  assert.throws(() => discoverInvariant(train.inputs, {}), /either/);
  assert.throws(
    () =>
      discoverInvariant(train.inputs, { time, derivatives: train.derivatives }),
    /either/,
  );
  assert.throws(() => discoverInvariant({ x: time }, { time }), /at least two/);
  assert.throws(
    () => discoverInvariant(train.inputs, { derivatives: { x: time } }),
    /Missing/,
  );
  assert.throws(
    () =>
      discoverInvariant(train.inputs, {
        derivatives: { x: time, v: time.map(() => 0) },
      }),
    /motion/,
  );
  assert.throws(
    () =>
      discoverInvariant(train.inputs, {
        derivatives: train.derivatives,
        maxComplexity: 2,
      }),
    /No finite model/,
  );
});
