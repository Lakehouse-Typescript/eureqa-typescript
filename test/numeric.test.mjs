import test from "node:test";
import assert from "node:assert/strict";
import {
  differentiate,
  regressionMetrics,
  parseTable,
} from "eureqa-typescript";

test("local polynomials recover an irregularly sampled cubic, including endpoints", () => {
  const times = [0, 0.07, 0.21, 0.3, 0.65, 0.87, 1.1, 1.4, 1.8, 2, 3.2];
  const functions = [
    (x) => 7 + 1.7 * x * x - 2 * x * x * x,
    (x) => 3.4 * x - 6 * x * x,
    (x) => 3.4 - 12 * x,
    () => -12,
  ];
  const y = times.map(functions[0]);
  for (const [order, fn] of functions.entries()) {
    const estimated = differentiate(times, y, { order });
    assert.ok(regressionMetrics(times.map(fn), estimated).rmse < 1e-10);
  }
});

test("each trial has its own endpoints and time origin", () => {
  const t = [0, 1, 2, 0, 1, 2],
    y = [1, 4, 7, 1000000, 999995, 999990];
  const derivative = differentiate(t, y, { trial: [0, 0, 0, 1, 1, 1] });
  assert.ok(regressionMetrics([3, 3, 3, -5, -5, -5], derivative).rmse < 1e-10);
  assert.throws(() => differentiate(t, y), /increase/);
  assert.throws(() => differentiate([0, 1, 1], [1, 2, 4]), /increase/);
  assert.throws(() => differentiate([0, 1], [0, 1], { window: 3 }), /window/);
  assert.throws(() => differentiate([0, 1], [0, 1], { order: 2 }), /degree/);
  assert.throws(() => differentiate([0, 1], [0, 1], { trial: [1] }), /trial/);
});

test("local smoothing improves derivatives of jittery measurements", () => {
  const t = Array.from({ length: 250 }, (_, i) => 0.01 * i);
  const y = t.map((x, i) => Math.sin(x) + 0.003 * Math.sin(2.9 * i));
  const truth = t.map(Math.cos);
  const short = differentiate(t, y, { window: 3 });
  const smooth = differentiate(t, y, { window: 17 });
  assert.ok(
    regressionMetrics(truth, smooth).rmse <
      regressionMetrics(truth, short).rmse / 5,
  );
});

test("metrics use the actual response as the baseline", () => {
  assert.deepEqual(regressionMetrics([1, 2, 3], [1, 1, 4]), {
    rmse: Math.sqrt(2 / 3),
    mae: 2 / 3,
    r2: 0,
  });
  assert.equal(regressionMetrics([1, 1], [1, 1]).r2, 1);
  assert.equal(regressionMetrics([1, 1], [0, 1]).r2, 0);
  assert.throws(() => regressionMetrics([1, 2], [1]), /predicted/);
});

test("metrics retain finite errors across very small and very large units", () => {
  for (const x of [1e-300, 1e308]) {
    const result = regressionMetrics([x, -x], [x, 0]);
    assert.ok(Math.abs(result.rmse / x - Math.SQRT1_2) < 1e-15);
    assert.equal(result.mae, x / 2);
    assert.ok(Math.abs(result.r2 - 0.5) < 1e-15);
    assert.deepEqual(regressionMetrics([x, -x], [0, 0]), {
      rmse: x,
      mae: x,
      r2: 0,
    });
    assert.deepEqual(regressionMetrics([x, -x], [x, -x]), {
      rmse: 0,
      mae: 0,
      r2: 1,
    });
  }
  const mixed = regressionMetrics([1e308, 1e-300], [1e308, 0]);
  assert.equal(mixed.mae, 5e-301);
  assert.ok(mixed.rmse > 0);
  const outlier = regressionMetrics([1e308, 0, 0, 0], [-1e308, 0, 0, 0]);
  assert.equal(outlier.rmse, 1e308);
  assert.equal(outlier.mae, 5e307);
});

test("aligned numeric tables retain row boundaries and tab-separated cells", () => {
  const t = parseTable(
    "\n  time     value  \r   0       1.5   \r  2       -3e-1  \n",
  );
  assert.deepEqual([...t.time], [0, 2]);
  assert.deepEqual([...t.value], [1.5, -0.3]);
  assert.throws(() => parseTable("\n  time   value\n  0  x \n"), /line 3/);
  assert.throws(() => parseTable("time\tvalue\n0\t1\t"), /columns/);
  assert.throws(() => parseTable("\ttime\n0"), /identifier/);
});
test("read named numeric columns with commas, tabs or spaces", () => {
  const expected = {
    θ: new Float64Array([0, 0.2]),
    v: new Float64Array([10, -4]),
  };
  for (const delimiter of [",", "\t", "  "]) {
    const text = [
      ['"θ"', "v"],
      [0, "1e1"],
      [".2", -4],
    ]
      .map((row) => row.join(delimiter))
      .join("\r\n");
    assert.deepEqual(parseTable("\ufeff" + text + "\n"), expected);
  }
  for (const text of [
    "",
    "a,b\n1,2,4",
    "x,x\n1,2",
    "a,b\n,3",
    "x\n0x10",
    "x\n1e999",
    "a,b\n1,,",
    "bad!\n1",
  ])
    assert.throws(() => parseTable(text));
});
