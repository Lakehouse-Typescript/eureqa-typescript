import test from "node:test";
import assert from "node:assert/strict";
import {
  binary,
  binaryOperators,
  compile,
  complexity,
  constant,
  evaluate,
  fitConstants,
  formatExpression,
  gradient,
  predict,
  readExpression,
  unary,
  unaryOperators,
  variable,
  variables,
} from "eureqa-typescript";

const x = variable("x"),
  y = variable("y");
const tree = binary(
  "/",
  binary("+", unary("sin", x), unary("square", y)),
  binary("-", x, y),
);

test("expression trees survive a JSON round trip and retain grouping", () => {
  const copy = readExpression(JSON.parse(JSON.stringify(tree)));
  assert.deepEqual(copy, tree);
  assert.equal(complexity(copy), 9);
  assert.deepEqual(variables(copy), ["x", "y"]);
  assert.equal(formatExpression(copy), "(sin(x) + y^2) / (x - y)");
  assert.equal(formatExpression(unary("cube", unary("square", x))), "(x^2)^3");
  assert.equal(formatExpression(unary("square", constant(-2))), "(-2)^2");
  assert.equal(
    formatExpression(binary("-", x, binary("+", y, x))),
    "x - (y + x)",
  );
  const value = (Math.sin(2) + 1) / (2 - 1);
  assert.equal(evaluate(tree, { x: 2, y: 1 }), value);
  assert.deepEqual(
    predict(copy, { x: [2, 0], y: [1, 1] }),
    new Float64Array([value, -1]),
  );
  assert.equal(compile(copy)({ x: 2, y: 1 }), value);
  assert.deepEqual(gradient(constant(1), {}), {});
});

test("automatic derivatives agree with finite differences for every operator", () => {
  for (const op of unaryOperators) {
    for (const pair of binaryOperators) {
      const arg = binary(pair, x, y);
      const expr = unary(op, arg);
      const row = { x: 1.27, y: 0.58 };
      const g = gradient(expr, row);
      const fn = compile(expr);
      for (const name of ["x", "y"]) {
        const eps = 1e-6;
        const estimate =
          (fn({ ...row, [name]: row[name] + eps }) -
            fn({ ...row, [name]: row[name] - eps })) /
          (2 * eps);
        assert.ok(Math.abs(g[name] - estimate) < 1e-7, formatExpression(expr));
      }
      assert.equal(fn(row), predict(expr, { x: [row.x], y: [row.y] })[0]);
    }
  }
});

test("gradient combines repeated variables across both sides of a quotient", () => {
  const z = variable("z");
  const expr = binary(
    "/",
    binary("+", binary("*", x, y), unary("square", z)),
    binary("-", x, z),
  );
  let reads = 0;
  const row = {
    get x() {
      reads++;
      return 4;
    },
    y: 3,
    z: 2,
  };
  assert.deepEqual(gradient(expr, row), { x: -2.5, y: 2, z: 6 });
  assert.equal(reads, 1);
  assert.throws(() => gradient(expr, { x: 2, y: 3, z: 2 }), /prediction/);
  assert.throws(() => gradient(expr, { x: 4, y: 3 }), /finite value for z/);
});

test("gradient preserves domain errors and singular derivatives at a single point", () => {
  const invalid = binary("/", constant(1), x);
  assert.throws(() => gradient(unary("tanh", invalid), { x: 0 }), /prediction/);
  const singular = binary("+", x, unary("sqrt", y));
  assert.throws(
    () => gradient(singular, { x: 1, y: 0 }),
    /derivative at index 0/,
  );
  assert.throws(() => gradient(unary("log", constant(-1)), {}), /domain/);
});

test("singularities and invalid intermediate values are reported consistently", () => {
  for (const expr of [
    binary("/", constant(1), x),
    unary("log", x),
    unary("tanh", binary("/", constant(1), x)),
  ]) {
    assert.throws(() => evaluate(expr, { x: 0 }), /domain/);
    assert.throws(() => predict(expr, { x: [0] }), /prediction/);
  }
  assert.throws(() => gradient(unary("abs", x), { x: 0 }), /derivative/);
  assert.throws(() => gradient(unary("sqrt", x), { x: 0 }), /derivative/);
  assert.throws(() => predict(tree, { x: [2] }), /Missing/);
  assert.throws(() => evaluate(x, {}), /finite/);
  assert.throws(() => predict(tree, { x: [2, 3], y: [1] }), /samples/);
  assert.throws(() => variable("a + b"), /identifier/);
  assert.throws(() => formatExpression(tree, 0), /precision/);
  assert.throws(
    () => readExpression({ op: "const", value: Infinity }),
    /finite/,
  );
  assert.throws(() => readExpression({ op: "call", arg: x }), /operator/);
  assert.throws(() => readExpression({ op: "+" }), /node/);
  assert.throws(() => readExpression(null), /node/);
  const cycle = { op: "sin" };
  cycle.arg = cycle;
  assert.throws(() => readExpression(cycle), /large/);
});

test("nonlinear parameter fitting supports fixed literals and immutable inputs", () => {
  const xs = Array.from({ length: 51 }, (_, i) => i / 10);
  const target = xs.map((x) => 4 * (1 - Math.exp(-0.71 * x)));
  const initial = binary(
    "*",
    constant(3),
    binary("-", constant(1), unary("exp", binary("*", constant(-0.4), x))),
  );
  const fitted = fitConstants(initial, { x: xs }, target, {
    parameters: [0, 2],
  });
  assert.ok(Math.abs(fitted.left.value - 4) < 1e-10);
  assert.equal(fitted.right.left.value, 1);
  assert.ok(Math.abs(fitted.right.right.arg.left.value + 0.71) < 1e-10);
  assert.equal(initial.left.value, 3);
  assert.deepEqual(
    fitConstants(initial, { x: xs }, target, { parameters: [] }),
    initial,
  );
  assert.throws(
    () => fitConstants(initial, { x: xs }, target, { parameters: [4] }),
    /parameter/,
  );
  assert.throws(
    () => fitConstants(variable("_p0"), { x: xs }, target),
    /Missing/,
  );
});
