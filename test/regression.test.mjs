import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  binary,
  complexity,
  differentiate,
  evaluate,
  parseTable,
  predict,
  regressionMetrics,
  symbolicRegression,
  unary,
  variable,
} from "eureqa-typescript";

const x = Array.from({ length: 121 }, (_, i) => (i - 60) / 20);
const z = x.map((_, i) => Math.sin(i * 2.7));

test("regression returns an ordered, nondominated frontier with accurate metrics", () => {
  const target = x.map((a, i) => 1.8 * a ** 2 - 0.7 * z[i] + 3.21);
  const { best, frontier } = symbolicRegression({ x, z }, target);
  assert.ok(best.error < 1e-12);
  assert.ok(frontier.length > 1);
  for (const [i, model] of frontier.entries()) {
    assert.equal(model.complexity, complexity(model.expression));
    assert.equal(
      model.error,
      regressionMetrics(target, predict(model.expression, { x, z })).rmse,
    );
    if (i) {
      assert.ok(model.complexity > frontier[i - 1].complexity);
      assert.ok(model.error < frontier[i - 1].error);
    }
  }
  assert.ok(
    Math.abs(
      evaluate(best.expression, { x: 4, z: 2 }) - (1.8 * 16 - 0.7 * 2 + 3.21),
    ) < 1e-10,
  );
});

test("regression fits a rational function across a zero input", () => {
  const y = x.map((a) => a / (1 + a * a));
  const { best } = symbolicRegression({ x }, y);
  assert.equal(best.error, 0);
  assert.equal(best.complexity, 6);
  assert.ok(Math.abs(evaluate(best.expression, { x: 7 }) - 7 / 50) < 1e-12);
});

test("learns frequency and phase inside a sine", () => {
  const y = x.map((a) => 1.3 * Math.sin(2.38 * a + 0.4) + 0.02);
  const { best } = symbolicRegression({ x }, y, { generations: 3 });
  assert.ok(best.error < 1e-9, best.equation);
  assert.ok(
    Math.abs(
      evaluate(best.expression, { x: 4.73 }) -
        (1.3 * Math.sin(2.38 * 4.73 + 0.4) + 0.02),
    ) < 1e-7,
  );
});

test("nested expressions evolve reproducibly with a small population", () => {
  const y = x.map((a) => Math.sin(a + Math.sin(a)));
  const options = { populationSize: 32, seed: 62, refine: false };
  const initial = symbolicRegression({ x, z }, y, {
    ...options,
    generations: 0,
  });
  const history = [];
  const result = symbolicRegression({ x, z }, y, {
    ...options,
    onProgress: (event) => history.push(event),
  });
  assert.ok(
    result.best.error < 1e-10 && result.best.error < initial.best.error,
  );
  assert.ok(result.generations > 0);
  assert.deepEqual(result, symbolicRegression({ x, z }, y, options));
  assert.equal(history.length, result.generations + 1);
  assert.equal(history.at(-1).evaluations, result.evaluations);
  for (let i = 1; i < history.length; i++)
    assert.ok(history[i].bestTrainingError <= history[i - 1].bestTrainingError);
});

test("the validation target never influences evolution or fitted coefficients", () => {
  const y = x.map((a, i) => Math.sin(a) + 0.017 * z[i]);
  const seenA = [],
    seenB = [];
  function run(target, seen) {
    return symbolicRegression({ x }, y, {
      validation: { inputs: { x }, target },
      populationSize: 32,
      onProgress: (event) => {
        seen.push(event);
        return event.generation < 2;
      },
    });
  }
  const r = run(x.map(Math.sin), seenA);
  const other = run(
    x.map(() => 0),
    seenB,
  );
  assert.equal(r.generations, 2);
  assert.deepEqual(seenA, seenB);
  assert.equal(r.validationRows, x.length);
  assert.equal(other.trainingRows, x.length);
  assert.equal(r.best.equation, "sin(x)");
  assert.ok(r.best.trainError > r.best.error);
  assert.notEqual(r.best.equation, other.best.equation);
});

test("seeds, operator selection, and node budgets constrain search", () => {
  const y = x.map((v, i) => Math.sin(v * z[i]));
  const seed = unary("sin", binary("*", variable("x"), variable("z")));
  const options = { unary: [], binary: [], generations: 0, maxComplexity: 4 };
  const plain = symbolicRegression({ x, z }, y, options);
  assert.ok(plain.best.error > 0.01);
  assert.ok(plain.frontier.every((m) => m.complexity <= 4));
  const seeded = symbolicRegression({ x, z }, y, { ...options, seeds: [seed] });
  assert.deepEqual(seeded.best.expression, seed);
  assert.throws(
    () => symbolicRegression({ x }, y, { seeds: [seed] }),
    /seed input/,
  );
  assert.throws(
    () => symbolicRegression({ x, z }, y, { seeds: [seed], maxComplexity: 3 }),
    /maxComplexity/,
  );
});

test("collinear predictors, constant responses and scales near zero", () => {
  const linear = x.map((v) => 4 * v + 2);
  const options = { unary: [], binary: [] };
  const fit = symbolicRegression(
    { x, copy: x, constant: x.map(() => 1) },
    linear,
    options,
  );
  assert.ok(fit.best.error < 1e-12);
  assert.equal(
    symbolicRegression(
      { x },
      x.map(() => 42),
    ).best.equation,
    "42",
  );
  const tiny = symbolicRegression(
    { x },
    x.map((v) => v * 1e-16),
    { ...options, intercept: false },
  );
  assert.ok(tiny.best.error < 1e-30);
  assert.equal(evaluate(tiny.best.expression, { x: 0 }), 0);
});

test("the bundled observations recover the driven pendulum from measured velocity", () => {
  const { time, theta, omega, torque } = parseTable(
    readFileSync(new URL("../examples/pendulum.csv", import.meta.url), "utf8"),
  );
  const alpha = differentiate(time, omega, { degree: 5 });
  const { best } = symbolicRegression({ theta, omega, torque }, alpha, {
    tolerance: 5e-5,
  });
  assert.ok(best.error < 2e-6);
  assert.equal(best.complexity, 12);
  for (const [angle, speed, input] of [
    [0.9, -0.7, 0.31],
    [0, 1, 0],
    [0, 0, 1],
    [-2.3, 0, 0],
  ]) {
    const prediction = evaluate(best.expression, {
      theta: angle,
      omega: speed,
      torque: input,
    });
    const expected =
      -13.07331629 * Math.sin(angle) - 0.15015797 * speed + 2.5026329 * input;
    assert.ok(Math.abs(prediction - expected) < 0.00001);
  }
});

test("invalid search settings, arrays and validation sets are rejected", () => {
  for (const option of [
    { populationSize: 0 },
    { generations: -1 },
    { seed: 0.123 },
    { maxTerms: 0 },
    { maxComplexity: 0 },
    { tolerance: NaN },
    { binary: ["^"] },
    { unary: ["unknown"] },
    { validation: { inputs: { z }, target: z } },
  ])
    assert.throws(() => symbolicRegression({ x }, z, option));
  for (const [inputs, y] of [
    [{}, [1]],
    [{ x: [] }, []],
    [{ x: [1] }, [1, 2]],
    [{ x: [2, NaN] }, [1, 2]],
    [{ x: [1] }, [Infinity]],
  ])
    assert.throws(() => symbolicRegression(inputs, y));
});

test("decay rates are fitted and redundant phases fall away", () => {
  const x = Array.from({ length: 125 }, (_, i) => (i - 62) / 22);
  for (const [fn, unary, size] of [
    [(x) => 2.1 * Math.exp(-1.6 * x), ["exp"], 6],
    [(x) => 0.35 * Math.cos(1.8 * x) + 5.5, ["sin", "cos", "square"], 8],
    [(x) => Math.sqrt(1 + x * x), ["sqrt", "square"], 5],
  ]) {
    const { best } = symbolicRegression({ x }, x.map(fn), {
      unary,
      generations: 2,
    });
    assert.ok(best.error < 1e-10, best.equation);
    assert.ok(best.complexity <= size, best.equation);
  }
});
