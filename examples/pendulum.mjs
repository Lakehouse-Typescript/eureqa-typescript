// Run `npm run demo` from the repository root.

import { readFile } from "node:fs/promises";
import {
  differentiate,
  parseTable,
  symbolicRegression,
} from "eureqa-typescript";

const { time, theta, omega, torque } = parseTable(
  await readFile(new URL("./pendulum.csv", import.meta.url), "utf8"),
);
const acceleration = differentiate(time, omega, { window: 9, degree: 5 });
const result = symbolicRegression({ theta, omega, torque }, acceleration, {
  tolerance: 0.00005,
});
console.log(`Learned from ${result.trainingRows} measurements`);
console.log("dω/dt =", result.best.equation, "rad/s²");
console.log("\nNodes     RMSE       Candidate equation");
for (const model of result.frontier) {
  console.log(
    String(model.complexity).padStart(5),
    model.error.toExponential(3).padStart(12),
    "  ",
    model.equation,
  );
  if (model === result.best) break;
}
