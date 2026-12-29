import test from "node:test";
import assert from "node:assert/strict";
import {
  differentiate,
  differentiateColumns,
  regressionMetrics,
  parseTable,
} from "eureqa-typescript";

test("trajectory columns recover both velocity and acceleration, including endpoints", () => {
  const time = Float64Array.from({ length: 101 }, (_, i) => i * 0.002);
  const qpos0 = time.map((t) => 1 - 4.905 * t ** 2);
  const qvel0 = time.map((t) => -9.81 * t);
  const rates = differentiateColumns(time, { qpos0, qvel0 });
  assert.deepEqual(Object.keys(rates), ["qpos0", "qvel0"]);
  assert.ok(rates.qpos0 instanceof Float64Array);
  assert.ok(rates.qvel0 instanceof Float64Array);
  for (let i = 0; i < time.length; i++) {
    assert.ok(Math.abs(rates.qpos0[i] - qvel0[i]) < 1e-11);
    assert.ok(Math.abs(rates.qvel0[i] + 9.81) < 1e-11);
  }
  rates.qpos0[0] = 0;
  assert.equal(qpos0[0], 1);
  assert.equal(qvel0[0], -0);
});

test("a changing interior timestamp and a trial reset refresh the shared fit", () => {
  const time = [0, 1, 2, 3, 4, 5, 6.1, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4];
  const trial = time.map((_, i) => Number(i >= 12));
  const x = time.map((t, i) => t ** 3 + trial[i] * 1e5);
  const y = time.map((t, i) => (trial[i] ? -1 : 1) * t ** 2);
  const inputs = { ["__proto__"]: x, constructor: y };
  for (let order = 0; order <= 3; order++) {
    const options = { trial, order, window: 5 };
    const rates = differentiateColumns(time, inputs, options);
    assert.ok(Object.hasOwn(rates, "__proto__"));
    assert.deepEqual(rates.__proto__, differentiate(time, x, options));
    assert.deepEqual(rates.constructor, differentiate(time, y, options));
    if (order === 1) {
      for (let i = 0; i < time.length; i++) {
        assert.ok(Math.abs(rates.__proto__[i] - 3 * time[i] ** 2) < 1e-10);
        assert.ok(
          Math.abs(rates.constructor[i] - (trial[i] ? -2 : 2) * time[i]) <
            1e-10,
        );
      }
    }
  }
});

test("trajectory validation identifies invalid columns", () => {
  const t = [0, 1, 2];
  assert.throws(() => differentiateColumns(t, {}), /at least one/);
  assert.throws(
    () => differentiateColumns(t, { x: t, v: [0, 1] }),
    /samples for v/,
  );
  assert.throws(
    () => differentiateColumns(t, { x: t, v: [0, NaN, 1] }),
    /v at index 1/,
  );
  assert.throws(() => differentiateColumns(t, { "q[0]": t }), /identifier/);
});

test("finite accelerations survive extreme time scales", () => {
  for (const [dt, x, expected] of [
    [1e155, 1e5, 2e-305],
    [1e-165, 1e-40, 2e290],
  ]) {
    const acceleration = differentiate([-dt, 0, dt], [x, 0, x], { order: 2 });
    for (const value of acceleration)
      assert.ok(Math.abs(value / expected - 1) < 1e-12);
  }
});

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
