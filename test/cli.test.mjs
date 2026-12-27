import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function cli(input, ...args) {
  const { status, stdout, stderr } = spawnSync(
    process.execPath,
    ["dist/cli.js", ...args],
    { input, encoding: "utf8" },
  );
  return { status, stdout, stderr };
}

test("fit, save and reload a model for predictions on unseen rows", (t) => {
  const folder = mkdtempSync(join(tmpdir(), "eureqa-"));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  const model = join(folder, "model.json"),
    validation = join(folder, "valid.csv");
  writeFileSync(validation, "x,y\n-3,-5\n5,11\n");
  const fit = cli(
    "x,y\n0,1\n1,3\n2,5\n3,7\n",
    "fit",
    "-",
    "--target",
    "y",
    "--inputs",
    "x",
    "--validation",
    validation,
    "--json",
  );
  assert.equal(fit.status, 0, fit.stderr);
  const result = JSON.parse(fit.stdout);
  assert.equal(result.validationRows, 2);
  assert.equal(result.best.error, 0);
  writeFileSync(model, fit.stdout);
  const predicted = cli(
    "x\n6\n-4\n",
    "predict",
    "-",
    "--model",
    model,
    "--json",
  );
  assert.equal(predicted.status, 0, predicted.stderr);
  assert.deepEqual(JSON.parse(predicted.stdout), [13, -7]);
});

test("fit a numerical derivative and recover an invariant from stdin", () => {
  const fit = cli(
    "",
    "fit",
    "examples/pendulum.csv",
    "--inputs",
    "theta,omega,torque",
    "--derivative",
    "omega",
    "--time",
    "time",
    "--degree",
    "5",
    "--tolerance",
    "5e-5",
    "--json",
  );
  assert.equal(fit.status, 0, fit.stderr);
  assert.match(JSON.parse(fit.stdout).best.equation, /sin\(theta\)/);
  const data = [
    "x v a",
    ...Array.from({ length: 90 }, (_, i) =>
      [Math.cos(i), -Math.sin(i), -Math.cos(i)].join(" "),
    ),
  ].join("\n");
  const invariant = cli(
    data,
    "invariant",
    "-",
    "--inputs",
    "x,v",
    "--rates",
    "v,a",
    "--unary",
    "square",
    "--binary",
    "*",
  );
  assert.equal(invariant.status, 0, invariant.stderr);
  assert.match(invariant.stdout, /\*.*(?:x\^2 \+ v\^2|v\^2 \+ x\^2)/);
});

test("CLI gives clean usage and actionable diagnostics", () => {
  assert.match(cli("", "--help").stdout, /eureqa-ts fit/);
  for (const args of [
    ["fit", "-", "--inputs", "x", "--target", "x"],
    ["fit", "-", "--inputs", "z", "--target", "v"],
    ["fit", "-", "--inputs", "x", "--derivative", "v"],
    ["fit", "-", "--inputs", "x", "--target", "v", "--seed", "abc"],
    ["invariant", "-", "--inputs", "x,v", "--rates", "v"],
    ["predict", "-"],
    ["other", "-"],
  ]) {
    const result = cli("x,v\n1,2\n3,4\n", ...args);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /^eureqa-ts: /);
    assert.equal(result.stdout, "");
  }
});
