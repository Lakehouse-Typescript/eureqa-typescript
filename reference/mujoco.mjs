import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { Simulation } from "../../mujoco-typescript/dist/index.js";
import {
  compile,
  differentiate,
  parseTable,
  regressionMetrics,
  symbolicRegression,
} from "eureqa-typescript";

const xml = await readFile(
  new URL("../../mujoco-typescript/examples/pendulum.xml", import.meta.url),
  "utf8",
);
const sim = new Simulation(xml);
const dt = sim.model.opt.timestep;
const fixture = new URL("../examples/pendulum.csv", import.meta.url);

function trainingData() {
  sim.reset("release");
  const drive = (t) => 0.47 * Math.sin(2.5 * t) + 0.31 * Math.cos(4.1 * t);
  const rows = ["time,theta,omega,torque"];
  for (let i = 0; i <= 4000; i++) {
    const t = i * dt;
    if (i % 5 === 0)
      rows.push(
        [t.toFixed(3), sim.data.qpos[0], sim.data.qvel[0], drive(t)].join(","),
      );
    sim.control([drive(t + dt / 2)]).step();
  }
  return rows.join("\n") + "\n";
}

const generated = trainingData();
if (process.argv.includes("--write")) await writeFile(fixture, generated);
const recorded = parseTable(await readFile(fixture, "utf8"));
for (const [key, column] of Object.entries(parseTable(generated))) {
  assert.ok(
    regressionMetrics(recorded[key], column).rmse < 1e-9,
    `Fixture differs in ${key}`,
  );
}
const { time, theta, omega, torque } = recorded;
const alpha = differentiate(time, omega, { window: 9, degree: 5 });
const result = symbolicRegression({ theta, omega, torque }, alpha, {
  tolerance: 0.00005,
});
console.log("Discovered acceleration", result.best.equation);
const acceleration = compile(result.best.expression);

// Both systems hold the same motor command for one timestep. Only the reference sees simulator state.
function step(q, v, u) {
  const a = (theta, omega) => acceleration({ theta, omega, torque: u });
  const k1 = a(q, v);
  const v2 = v + (dt * k1) / 2,
    k2 = a(q + (dt * v) / 2, v2);
  const v3 = v + (dt * k2) / 2,
    k3 = a(q + (dt * v2) / 2, v3);
  const v4 = v + dt * k3,
    k4 = a(q + dt * v3, v4);
  return [
    q + (dt * (v + 2 * v2 + 2 * v3 + v4)) / 6,
    v + (dt * (k1 + 2 * k2 + 2 * k3 + k4)) / 6,
  ];
}

for (const [name, angle, velocity, drive] of [
  [
    "Changed drive",
    0.75,
    0,
    (t) => 0.65 * Math.cos(1.73 * t) - 0.35 * Math.sin(3.25 * t),
  ],
  ["Free oscillation", -1.3, 0, () => 0],
  ["Initial velocity", 0, 2.7, () => 0],
]) {
  sim.reset();
  sim.data.qpos[0] = angle;
  sim.data.qvel[0] = velocity;
  let q = angle,
    v = velocity;
  const truth = [],
    prediction = [];
  for (let i = 0; i < Math.round(10 / dt); i++) {
    const u = drive((i + 0.5) * dt);
    sim.control([u]).step();
    [q, v] = step(q, v, u);
    truth.push(sim.data.qpos[0]);
    prediction.push(q);
  }
  const degrees = (regressionMetrics(truth, prediction).rmse * 180) / Math.PI;
  console.log(`${name}  ${degrees.toPrecision(5)}° angular RMSE over 10 s`);
  assert.ok(degrees < 0.01);
}
