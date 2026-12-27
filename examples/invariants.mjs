import { discoverInvariant, predict, scoreInvariant } from "eureqa-typescript";

function orbit(amplitude, phase) {
  const time = Array.from({ length: 320 }, (_, i) => i * 0.01);
  const x = time.map((t) => amplitude * Math.cos(2 * t + phase));
  const v = time.map((t) => -2 * amplitude * Math.sin(2 * t + phase));
  return { inputs: { x, v }, time, smoothing: { degree: 5 } };
}

const train = orbit(1.1, 0.28);
const validation = orbit(1.7, 0.73);
const result = discoverInvariant(train.inputs, {
  time: train.time,
  smoothing: train.smoothing,
  validation,
  tolerance: 1e-4,
});
const law = result.best.expression;
console.log("Conserved quantity", result.best.equation);
for (const orbit of [train, validation]) {
  const values = predict(law, orbit.inputs);
  const metrics = scoreInvariant(law, orbit.inputs, orbit);
  console.log(
    `Range ${Math.min(...values).toFixed(7)} to ${Math.max(...values).toFixed(7)}   relative drift ${metrics.relativeDrift.toExponential(2)}`,
  );
}
